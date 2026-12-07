"""DEEP model: cached SHuBERT features -> fusion layer -> ByT5.

SHuBERT runs offline in its own environment and saves every encoder layer per sentence as
(L, T, 768). Here a learned softmax-weighted sum combines the layers, a linear projection maps
the result to ByT5's width, and ByT5 (encoder and decoder) is fine-tuned to produce the
English sentence byte by byte, following SHuBERT's translation setup.

Shapes: B batch, L SHuBERT layers, T frames, D SHuBERT width (768), E ByT5 width, S output bytes.
"""
import math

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


# ---------------------------------------------------------------- beam search with repetition blocking

def _banned_bytes(seq: bytearray, n: int) -> set[int]:
    """Bytes that would repeat an n-byte sequence already in seq (no_repeat_ngram on bytes)."""
    if n <= 1 or len(seq) < n - 1:
        return set()
    tail = bytes(seq[-(n - 1):])
    banned, pos = set(), seq.find(tail)
    while 0 <= pos < len(seq) - (n - 1):
        banned.add(seq[pos + n - 1])
        pos = seq.find(tail, pos + 1)
    return banned


@torch.no_grad()
def beam_translate(model: DeepSeq2Seq, layers: torch.Tensor, frame_pad: torch.Tensor,
                   max_new_tokens: int, beams: int = 4, no_repeat_ngram: int = 10,
                   length_penalty: float = 1.0) -> list[tuple[list[int], float]]:
    """Beam search that never repeats an n-byte sequence; returns (byte ids, confidence) per input.

    no_repeat_ngram is in bytes: 10 bytes is about two to three words, enough to stop loops
    like "be able to be able to". Beams are ranked by summed log-probability divided by
    length ** length_penalty. Confidence is exp(mean log-probability) of the chosen bytes under
    the model, including the end token, the same definition as greedy decoding uses.
    Plain loop (no key/value cache), like generate(), so it does not depend on Transformers'
    generation internals.
    """
    from transformers.modeling_outputs import BaseModelOutput

    cfg = model.t5.config
    start, eos, offset = cfg.decoder_start_token_id, cfg.eos_token_id, 3  # ByT5: id = byte + 3
    b, k, dev = layers.size(0), beams, layers.device
    mask = (~frame_pad).long()
    hidden = model.t5.get_encoder()(inputs_embeds=model.fusion(layers),
                                    attention_mask=mask).last_hidden_state
    enc = BaseModelOutput(last_hidden_state=hidden.repeat_interleave(k, 0))
    mask_k = mask.repeat_interleave(k, 0)

    # One entry per active hypothesis, k per input: ids, bytes, score, sum of model log-probs.
    ids = [[start] for _ in range(b * k)]
    seqs = [bytearray() for _ in range(b * k)]
    score = torch.full((b, k), float("-inf"), device=dev)
    score[:, 0] = 0.0  # all beams start identical; keep only one alive at first
    raw = [0.0] * (b * k)
    finished: list[list[tuple[float, list[int], float]]] = [[] for _ in range(b)]
    done = [False] * b

    for step in range(max_new_tokens):
        tokens = torch.tensor(ids, device=dev)
        logp = model.t5(encoder_outputs=enc, attention_mask=mask_k, decoder_input_ids=tokens,
                        use_cache=False).logits[:, -1].float().log_softmax(-1)   # (b*k, V)
        blocked = logp.clone()
        for i, seq in enumerate(seqs):
            banned = _banned_bytes(seq, no_repeat_ngram)
            if banned:
                blocked[i, [x + offset for x in banned]] = float("-inf")
        vocab = logp.size(-1)
        cand = (score.view(-1, 1) + blocked).view(b, k * vocab)
        top_scores, top_idx = cand.topk(2 * k, dim=1)
        top_scores, top_idx = top_scores.tolist(), top_idx.tolist()

        new_ids, new_seqs, new_raw = [], [], []
        new_score = torch.full((b, k), float("-inf"), device=dev)
        for bi in range(b):
            slot = 0
            for s, flat in zip(top_scores[bi], top_idx[bi]):
                if done[bi] or slot == k or s == float("-inf"):
                    break
                parent, tok = bi * k + flat // vocab, flat % vocab
                if tok == eos:
                    length = len(ids[parent])  # generated bytes + end token
                    conf = math.exp((raw[parent] + logp[parent, tok].item()) / length)
                    finished[bi].append((s / length ** length_penalty, ids[parent][1:], conf))
                    continue
                new_ids.append(ids[parent] + [tok])
                seq = bytearray(seqs[parent])
                if offset <= tok < offset + 256:
                    seq.append(tok - offset)
                new_seqs.append(seq)
                new_raw.append(raw[parent] + logp[parent, tok].item())
                new_score[bi, slot] = s
                slot += 1
            if len(finished[bi]) >= k:
                done[bi] = True
            while slot < k:  # keep k entries per input; dead ones have score -inf
                new_ids.append(ids[bi * k] + [eos]); new_seqs.append(bytearray()); new_raw.append(0.0)
                slot += 1
        ids, seqs, raw, score = new_ids, new_seqs, new_raw, new_score
        if all(done):
            break

    results = []
    for bi in range(b):
        if finished[bi]:
            _, out, conf = max(finished[bi], key=lambda f: f[0])
        else:  # nothing ended within max_new_tokens: take the best active beam
            best = bi * k + int(score[bi].argmax())
            out = ids[best][1:]
            conf = math.exp(raw[best] / max(len(out), 1))
        results.append((out, conf))
    return results


# ---------------------------------------------------------------- one place that builds the model

def build_model(enc: dict, dec: dict, settings: dict, pretrained: bool = True) -> DeepSeq2Seq:
    """Build DeepSeq2Seq from config, optionally wrapping ByT5 with LoRA.

    settings: label_smoothing, decoder_dropout, mask_id, and lora (None, or a dict with r,
    alpha, dropout, targets). With LoRA, only the adapters and the fusion layer train; ByT5's
    original weights stay frozen.
    """
    from transformers import T5Config, T5ForConditionalGeneration

    raw_config, _ = T5Config.get_config_dict(dec["checkpoint"])
    t5_config = T5Config.from_dict(raw_config)
    # Transformers 5 can ignore the legacy JSON field during config construction. ByT5-small
    # uses an untied output head; tying it overwrites the trained head when loading a checkpoint.
    if "tie_word_embeddings" in raw_config:
        t5_config.tie_word_embeddings = raw_config["tie_word_embeddings"]
    t5 = (T5ForConditionalGeneration.from_pretrained(dec["checkpoint"], config=t5_config)
          if pretrained else T5ForConditionalGeneration(t5_config))
    model = DeepSeq2Seq(t5, enc["layers"], enc["dim"], enc["dropout"],
                        settings.get("label_smoothing", 0.0), settings.get("decoder_dropout", 0.0),
                        settings.get("mask_id", 2))
    if settings.get("lora"):
        add_lora(model, settings["lora"])
    return model


def add_lora(model: DeepSeq2Seq, lora: dict) -> DeepSeq2Seq:
    """Wrap model.t5 with LoRA adapters in place; ByT5's own weights are then frozen.

    Separate from build_model so a fully fine-tuned checkpoint can be loaded first and LoRA
    added on top of it (a LoRA-wrapped model has different parameter names).
    """
    from peft import LoraConfig, get_peft_model
    model.t5 = get_peft_model(model.t5, LoraConfig(r=lora["r"], lora_alpha=lora["alpha"],
                                                   lora_dropout=lora["dropout"],
                                                   target_modules=lora["targets"],
                                                   task_type="SEQ_2_SEQ_LM"))
    return model
