"""SHuBERT in plain PyTorch: loads the released weights without fairseq.

Mirrors fairseq's SHubertModel (examples/shubert/models/shubert.py) and the wav2vec 2.0
TransformerEncoder it uses (fairseq/models/wav2vec/wav2vec2.py) at inference time, with the
same parameter names, so the original state dict loads directly:

    from asl_translate.models.shubert import SHuBERT
    model = SHuBERT.from_checkpoint("weights/shubert_state_dict.pt").eval()
    out = model(face, left_hand, right_hand, body)   # each (B, T, D)
    out["layer_results"]   # 12 x (B, T, 768): what SHuBERT's inference script saves
    out["hidden_states"]   # 12 x (B, T, 768): each layer's final output

Inputs: face/left_hand/right_hand are (B, T, 384) DINOv2 features, body is (B, T, 14).
padding_mask is (B, T) bool, True = padding (needed only when batching different lengths).

Export the state dict once, in the fairseq environment (the full checkpoint also pickles
fairseq config objects, which cannot be loaded without fairseq):

    ck = torch.load("weights/checkpoint_836_400000.pt", map_location="cpu", weights_only=False)
    torch.save(ck["model"], "weights/shubert_state_dict.pt")
"""
import torch
import torch.nn.functional as F
from torch import nn

# Pretraining-only parameters in the checkpoint that inference does not use.
UNUSED_PREFIXES = ("mask_emb", "layer_norm.", "heads.", "final_proj.", "label_embs_concat")


class SelfAttention(nn.Module):
    """fairseq MultiheadAttention (self-attention case) with the same parameter names."""

    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.q_proj, self.k_proj = nn.Linear(dim, dim), nn.Linear(dim, dim)
        self.v_proj, self.out_proj = nn.Linear(dim, dim), nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, padding_mask: torch.Tensor | None) -> torch.Tensor:
        b, t, d = x.shape
        split = lambda y: y.view(b, t, self.heads, d // self.heads).transpose(1, 2)  # noqa: E731
        q, k, v = split(self.q_proj(x)), split(self.k_proj(x)), split(self.v_proj(x))
        mask = None if padding_mask is None else ~padding_mask[:, None, None, :]  # True = attend
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)          # (B, H, T, d/H)
        return self.out_proj(y.transpose(1, 2).reshape(b, t, d))


class EncoderLayer(nn.Module):
    """wav2vec 2.0 TransformerSentenceEncoderLayer, post-norm (layer_norm_first=False)."""

    def __init__(self, dim: int, ffn: int, heads: int):
        super().__init__()
        self.self_attn = SelfAttention(dim, heads)
        self.self_attn_layer_norm = nn.LayerNorm(dim)
        self.fc1, self.fc2 = nn.Linear(dim, ffn), nn.Linear(ffn, dim)
        self.final_layer_norm = nn.LayerNorm(dim)

    def forward(self, x, padding_mask):
        x = self.self_attn_layer_norm(x + self.self_attn(x, padding_mask))
        layer_result = self.fc2(F.gelu(self.fc1(x)))  # what SHuBERT's inference script saves
        x = self.final_layer_norm(x + layer_result)
        return x, layer_result


class PosConv(nn.Module):
    """Grouped convolutional positional embedding: Conv1d, drop last frame if kernel is even, GELU.

    The checkpoint stores the convolution with weight norm (weight_g, weight_v); it is folded
    into a plain weight when loading, so the module named "0" matches fairseq's Sequential.
    """

    def __init__(self, dim: int, kernel: int, groups: int):
        super().__init__()
        self.add_module("0", nn.Conv1d(dim, dim, kernel, padding=kernel // 2, groups=groups))
        self.remove = 1 if kernel % 2 == 0 else 0

    def forward(self, x):                                  # (B, T, D)
        y = getattr(self, "0")(x.transpose(1, 2))
        if self.remove:
            y = y[:, :, : -self.remove]
        return F.gelu(y).transpose(1, 2)


class Encoder(nn.Module):
    def __init__(self, dim, ffn, heads, n_layers, kernel, groups):
        super().__init__()
        self.pos_conv = PosConv(dim, kernel, groups)
        self.layers = nn.ModuleList(EncoderLayer(dim, ffn, heads) for _ in range(n_layers))
        self.layer_norm = nn.LayerNorm(dim)

    def forward(self, x, padding_mask=None):
        if padding_mask is not None:
            x = x.masked_fill(padding_mask[..., None], 0.0)
        x = self.layer_norm(x + self.pos_conv(x))         # post-norm: LayerNorm before the layers
        layer_results, hidden_states = [], []
        for layer in self.layers:
            x, layer_result = layer(x, padding_mask)
            layer_results.append(layer_result)
            hidden_states.append(x)
        return x, layer_results, hidden_states


class SHuBERT(nn.Module):
    def __init__(self, channel_dim=384, pose_dim=14, intermediate_dim=1024, dim=768, ffn=3072,
                 heads=12, n_layers=12, conv_kernel=32, conv_groups=16):
        super().__init__()
        part = intermediate_dim // 4
        self.layer_norm_face = nn.LayerNorm(channel_dim)
        self.layer_norm_lhand = nn.LayerNorm(channel_dim)
        self.layer_norm_rhand = nn.LayerNorm(channel_dim)
        self.layer_norm_body = nn.LayerNorm(pose_dim)
        self.face_proj = nn.Linear(channel_dim, part)
        self.left_hand_proj = nn.Linear(channel_dim, part)
        self.right_hand_proj = nn.Linear(channel_dim, part)
        self.body_posture_proj = nn.Linear(pose_dim, part)
        self.post_extract_proj = nn.Linear(intermediate_dim, dim)
        self.encoder = Encoder(dim, ffn, heads, n_layers, conv_kernel, conv_groups)

    def forward(self, face, left_hand, right_hand, body, padding_mask=None) -> dict:
        streams = [self.face_proj(self.layer_norm_face(face)),
                   self.left_hand_proj(self.layer_norm_lhand(left_hand)),
                   self.right_hand_proj(self.layer_norm_rhand(right_hand)),
                   self.body_posture_proj(self.layer_norm_body(body))]
        x = torch.stack(streams, dim=2).flatten(2)        # (B, T, 4 x 256), same order as fairseq
        x, layer_results, hidden_states = self.encoder(self.post_extract_proj(x), padding_mask)
        return {"x": x, "layer_results": layer_results, "hidden_states": hidden_states}

    @classmethod
    def from_checkpoint(cls, path: str, heads: int = 12) -> "SHuBERT":
        """Build from a saved state dict (or full checkpoint), inferring sizes from tensor shapes."""
        state = torch.load(path, map_location="cpu", weights_only=False)
        state = state.get("model", state)
        state = {k: v for k, v in state.items() if not k.startswith(UNUSED_PREFIXES)}
        state = fold_weight_norm(state)
        conv = state["encoder.pos_conv.0.weight"]          # (dim, dim / groups, kernel)
        n_layers = 1 + max(int(k.split(".")[2]) for k in state if k.startswith("encoder.layers."))
        model = cls(channel_dim=state["face_proj.weight"].shape[1],
                    pose_dim=state["body_posture_proj.weight"].shape[1],
                    intermediate_dim=state["post_extract_proj.weight"].shape[1],
                    dim=state["post_extract_proj.weight"].shape[0],
                    ffn=state["encoder.layers.0.fc1.weight"].shape[0],
                    heads=heads, n_layers=n_layers,
                    conv_kernel=conv.shape[2], conv_groups=conv.shape[0] // conv.shape[1])
        model.load_state_dict(state, strict=True)          # any mismatch fails loudly
        return model


def fold_weight_norm(state: dict) -> dict:
    """Turn weight-norm parameters (old weight_g/weight_v or new parametrizations) into a weight.

    fairseq applies weight norm with dim=2, so the norm is taken over dims 0 and 1.
    """
    out = dict(state)
    pairs = [("encoder.pos_conv.0.weight_g", "encoder.pos_conv.0.weight_v"),
             ("encoder.pos_conv.0.parametrizations.weight.original0",
              "encoder.pos_conv.0.parametrizations.weight.original1")]
    for g_key, v_key in pairs:
        if g_key in out and v_key in out:
            g, v = out.pop(g_key), out.pop(v_key)
            out["encoder.pos_conv.0.weight"] = v * (g / v.norm(dim=(0, 1), keepdim=True))
    return out