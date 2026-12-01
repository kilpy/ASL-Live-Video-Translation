"""DEEP model: cached SHuBERT features -> fusion layer -> ByT5.

SHuBERT runs offline in its own environment and saves every encoder layer per sentence as
(L, T, 768). Here a learned softmax-weighted sum combines the layers, a linear projection maps
the result to ByT5's width, and ByT5 (encoder and decoder) is fine-tuned to produce the
English sentence byte by byte, following SHuBERT's translation setup.

Shapes: B batch, L SHuBERT layers, T frames, D SHuBERT width (768), E ByT5 width, S output bytes.
"""
import torch
from torch import nn


class LayerFusion(nn.Module):
    """(B, L, T, D) SHuBERT layers -> (B, T, E) inputs for ByT5's encoder."""

    def __init__(self, n_layers: int, in_dim: int, out_dim: int, dropout: float):
        super().__init__()
        self.weights = nn.Parameter(torch.zeros(n_layers))  # softmax(0) = equal weights at start
        self.norm = nn.LayerNorm(in_dim)
        self.proj = nn.Linear(in_dim, out_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, layers: torch.Tensor) -> torch.Tensor:
        mixed = torch.einsum("l,bltd->btd", self.weights.softmax(0), layers)  # (B, T, D)
        return self.dropout(self.proj(self.norm(mixed)))                     # (B, T, E)


class DeepSeq2Seq(nn.Module):
    """Fusion layer plus a Hugging Face T5-style encoder-decoder such as ByT5."""

    def __init__(self, t5, n_layers: int, in_dim: int, dropout: float, label_smoothing: float,
                 decoder_dropout: float = 0.0, mask_id: int = 2):
        super().__init__()
        self.t5 = t5
        self.fusion = LayerFusion(n_layers, in_dim, t5.config.d_model, dropout)
        self.loss_fn = nn.CrossEntropyLoss(ignore_index=-100, label_smoothing=label_smoothing)
        # Decoder input dropout: during training, hide this share of the previous bytes the
        # decoder sees (replacing them with mask_id, ByT5's <unk>), so it cannot reconstruct a
        # sentence from its own prefix and must use the video.
        self.decoder_dropout, self.mask_id = decoder_dropout, mask_id

    def forward(self, layers: torch.Tensor, frame_pad: torch.Tensor,
                labels: torch.Tensor) -> torch.Tensor:
        """Teacher-forced loss.

        layers: (B, L, T, D); frame_pad: (B, T) bool, True = padding;
        labels: (B, S) byte ids ending in EOS, with -100 at padded positions.
        """
        cfg = self.t5.config
        start = labels.new_full((labels.size(0), 1), cfg.decoder_start_token_id)
        decoder_inputs = torch.cat([start, labels[:, :-1]], dim=1)  # (B, S): shifted right
        decoder_inputs = decoder_inputs.masked_fill(decoder_inputs == -100, cfg.pad_token_id)
        if self.training and self.decoder_dropout > 0:
            hide = torch.rand(decoder_inputs.shape, device=labels.device) < self.decoder_dropout
            hide[:, 0] = False                         # always keep the start token
            decoder_inputs = decoder_inputs.masked_fill(hide, self.mask_id)
        out = self.t5(inputs_embeds=self.fusion(layers), attention_mask=(~frame_pad).long(),
                      decoder_input_ids=decoder_inputs)
        # Recompute the loss ourselves to apply label smoothing (Hugging Face's has none).
        return self.loss_fn(out.logits.reshape(-1, out.logits.size(-1)), labels.reshape(-1))

    @torch.no_grad()
    def generate(self, layers: torch.Tensor, frame_pad: torch.Tensor,
                 max_new_tokens: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Greedy decoding, one byte per step, like the baseline's generate().

        A plain loop rather than Hugging Face's generate(), whose caching internals change
        between versions. Returns ids (B, S) without the decoder start token, and the
        log-probability of each generated id (B, S), with 0 after each row's first EOS.
        """
        cfg = self.t5.config
        mask = (~frame_pad).long()
        encoder_outputs = self.t5.get_encoder()(inputs_embeds=self.fusion(layers),
                                                attention_mask=mask)      # encode once
        tokens = torch.full((layers.size(0), 1), cfg.decoder_start_token_id,
                            dtype=torch.long, device=layers.device)       # (B, 1)
        finished = torch.zeros(layers.size(0), dtype=torch.bool, device=layers.device)
        logps = []
        for _ in range(max_new_tokens):
            logits = self.t5(encoder_outputs=encoder_outputs, attention_mask=mask,
                             decoder_input_ids=tokens, use_cache=False).logits[:, -1]  # (B, V)
            best, next_token = logits.log_softmax(-1).max(-1)                # (B,), (B,)
            next_token = next_token.masked_fill(finished, cfg.pad_token_id)  # stop finished rows
            logps.append(best.masked_fill(finished, 0.0))
            tokens = torch.cat([tokens, next_token[:, None]], dim=1)
            finished |= next_token == cfg.eos_token_id
            if finished.all():
                break
        return tokens[:, 1:], torch.stack(logps, dim=1)                     # (B, S), (B, S)