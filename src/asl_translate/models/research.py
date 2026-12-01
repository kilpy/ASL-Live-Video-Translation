"""Research harness for improving BASELINE on the sports subsets. One run per call:

    uv run python -m asl_translate.models.research --name base --encoder gru --decoder scratch
    uv run python -m asl_translate.models.research --name t5 --decoder hf --pretrained t5-small
    uv run python -m asl_translate.models.research --leaderboard

Variants:
  --encoder gru | transformer | mla   GRU (BASELINE), pre-norm Transformer, or Transformer with
                                      multi-head latent attention (keys/values from a low-rank latent)
  --decoder scratch | hf              word-level Transformer decoder trained from scratch, or a
                                      pretrained seq2seq model (T5, BART...) fed pose embeddings
  --augment                           rotation, scale, shift, speed, frame drop and noise on poses
  --beam, --no_repeat                 final decoding: beam width and n-gram repeat blocking

Checkpoints are chosen on val (every --eval_every epochs, greedy decoding). The final val score
uses the requested beam. --test also scores the selected checkpoint on the test split once; the
test split never influences any choice. Results: reports/research/results.jsonl, leaderboard.md.
"""
import argparse
import json
import math
import time
import zipfile
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import sacrebleu
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset

from asl_translate.config import REPO_ROOT, load_config, set_seed
from asl_translate.data import load_annotations, tokenize
from asl_translate.models.baseline import PoseGRUEncoder
from asl_translate.models.train import ensure_sports, git, normalize
from asl_translate.pose import folder

OUT = REPO_ROOT / "reports" / "research"
PAD, BOS, EOS, UNK = "<pad>", "<bos>", "<eos>", "<unk>"


# ---------------------------------------------------------------- data


def ensure_test(data: dict, source: str) -> Path:
    """Download and unpack the sports test split for one estimator (used only with --test)."""
    from huggingface_hub import hf_hub_download

    hub, root = data["processed_hub"], data["processed"] / "sports"
    out = root / folder(source) / "test"
    if not any(out.glob("*.npz")):
        path = hf_hub_download(hub["repo"], f"sports/features/{source}/test.zip",
                               repo_type="dataset", revision=hub["revision"],
                               local_dir=data["processed"])
        with zipfile.ZipFile(path) as z:
            z.extractall(root)
    return out


OP_POSE = [0, 5, 2, 6, 3, 7, 4]  # BODY_25 nose, L/R shoulders, L/R elbows, L/R wrists


def as_mediapipe(points: np.ndarray, detected: np.ndarray, fps_in: float = 15,
                 fps_out: float = 12) -> tuple[np.ndarray, np.ndarray]:
    """OpenPose (T, 67, 2) BODY_25 + both hands -> MediaPipe's reduced layout: 7 pose points in
    MediaPipe order, left hand, right hand (49 points; both use the same 21-point hand) and the
    3 part flags, resampled from fps_in to fps_out (the sports features' rate).

    Checked on 120 val sentences in both sets: after shoulder normalization the mapped points
    are 0.05 (pose) / 0.2 (hands) shoulder widths from MediaPipe's, 0.5 with the hands swapped.
    """
    left, right = list(range(25, 46)), list(range(46, 67))
    flags = np.stack([detected[:, OP_POSE].any(1), detected[:, left].any(1),
                      detected[:, right].any(1)], axis=1)
    keep = np.round(np.linspace(0, len(points) - 1,
                                max(1, round(len(points) * fps_out / fps_in)))).astype(int)
    return points[:, OP_POSE + left + right][keep], flags[keep]


def load_poses(directory: Path, sentences: dict[str, str], source: str, layout: str | None = None):
    """(points (T, P, 2), detected (T, K), reference) per sentence, shoulder-normalized."""
    items = []
    for path in sorted(directory.glob("*.npz"), key=lambda p: p.name):
        if path.stem not in sentences:
            continue
        with np.load(path) as f:
            points = np.nan_to_num(f["points"].astype(np.float32))
            detected = f["detected"].astype(np.float32)
        frame_source = source
        if layout == "mediapipe" and source == "openpose":
            points, detected = as_mediapipe(points, detected.astype(bool))
            detected, frame_source = detected.astype(np.float32), "mediapipe"
        items.append((normalize(points, frame_source), detected,
                      " ".join(tokenize(sentences[path.stem]))))
    return items


class PoseDataset(Dataset):
    """Flattened per-frame features, optionally augmented, capped at max_frames."""

    def __init__(self, items, max_frames: int, augment: bool, rng: np.random.Generator):
        self.items, self.max_frames, self.augment, self.rng = items, max_frames, augment, rng

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        points, detected, reference = self.items[i]
        if self.augment:
            points, detected = self.jitter(points, detected)
        if len(points) > self.max_frames:  # keep the whole sentence, evenly subsampled
            keep = np.linspace(0, len(points) - 1, self.max_frames).astype(int)
            points, detected = points[keep], detected[keep]
        features = np.concatenate([points.reshape(len(points), -1), detected], axis=1)
        return features.astype(np.float32), reference

    def jitter(self, points, detected):
        """Random affine (rotate, scale, shift), speed change, frame drop and noise."""
        rng = self.rng
        angle = np.deg2rad(rng.uniform(-10, 10))
        rotate = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        scale = rng.uniform(0.85, 1.15, size=2)
        points = points @ (rotate * scale).T + rng.uniform(-0.1, 0.1, size=2)
        n = len(points)
        speed = rng.uniform(0.8, 1.2)
        index = np.round(np.linspace(0, n - 1, max(2, round(n / speed)))).astype(int)
        keep = index[rng.random(len(index)) > 0.1]
        index = keep if len(keep) >= 2 else index
        points, detected = points[index], detected[index]
        points = points + rng.normal(0, 0.01, size=points.shape)
        return points.astype(np.float32), detected


def collate(batch):
    """Pad frames; return (frames (B, T, F), frame_pad (B, T) True = padding, references)."""
    frames = [torch.from_numpy(f) for f, _ in batch]
    lengths = torch.tensor([len(f) for f in frames])
    padded = nn.utils.rnn.pad_sequence(frames, batch_first=True)
    return padded, torch.arange(padded.size(1))[None] >= lengths[:, None], [r for _, r in batch]


# ---------------------------------------------------------------- encoders


class Attention(nn.Module):
    """Self-attention. With `latent`, multi-head latent attention (DeepSeek-V2): keys and values
    are up-projected from one shared low-rank latent per frame instead of full-rank projections."""

    def __init__(self, d: int, heads: int, dropout: float, latent: int | None = None):
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.q = nn.Linear(d, d)
        if latent:
            self.down = nn.Sequential(nn.Linear(d, latent), nn.LayerNorm(latent))
            self.k, self.v = nn.Linear(latent, d), nn.Linear(latent, d)
        else:
            self.down = nn.Identity()
            self.k, self.v = nn.Linear(d, d), nn.Linear(d, d)
        self.out = nn.Linear(d, d)

    def forward(self, x: torch.Tensor, pad: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        c = self.down(x)

        def split(y):
            return y.view(b, t, self.heads, d // self.heads).transpose(1, 2)

        y = F.scaled_dot_product_attention(
            split(self.q(x)), split(self.k(c)), split(self.v(c)), attn_mask=~pad[:, None, None, :],
            dropout_p=self.dropout if self.training else 0.0)
        return self.out(y.transpose(1, 2).reshape(b, t, d))


class Block(nn.Module):
    """Pre-norm Transformer encoder layer."""

    def __init__(self, d, heads, ff, dropout, latent):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = Attention(d, heads, dropout, latent)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(ff, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, pad):
        x = x + self.drop(self.attn(self.n1(x), pad))
        return x + self.drop(self.ff(self.n2(x)))


def sinusoid(t: int, d: int, device) -> torch.Tensor:
    position = torch.arange(t, device=device, dtype=torch.float32)[:, None]
    rate = torch.exp(torch.arange(0, d, 2, device=device) * (-math.log(10000.0) / d))
    pe = torch.zeros(t, d, device=device)
    pe[:, 0::2], pe[:, 1::2] = torch.sin(position * rate), torch.cos(position * rate)
    return pe


class TransformerPoseEncoder(nn.Module):
    """Frames -> linear -> stride-2 temporal conv -> sinusoidal positions -> pre-norm layers."""

    def __init__(self, in_dim, d, layers, heads, ff, dropout, latent=None):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(in_dim, d), nn.GELU(), nn.Dropout(dropout))
        self.conv = nn.Conv1d(d, d, kernel_size=5, stride=2, padding=2)
        self.blocks = nn.ModuleList(Block(d, heads, ff, dropout, latent) for _ in range(layers))
        self.norm = nn.LayerNorm(d)

    def forward(self, frames, pad):
        x = F.gelu(self.conv(self.proj(frames).transpose(1, 2))).transpose(1, 2)  # (B, T/2, D)
        lengths = (~pad).sum(1)
        pad = torch.arange(x.size(1), device=x.device)[None] >= ((lengths + 1) // 2)[:, None]
        x = x + sinusoid(x.size(1), x.size(2), x.device)
        for block in self.blocks:
            x = block(x, pad)
        return self.norm(x), pad


class GRUEncoder(nn.Module):
    """BASELINE's encoder, returning the unchanged padding mask."""

    def __init__(self, in_dim, d, hidden, layers, dropout):
        super().__init__()
        self.gru = PoseGRUEncoder(in_dim, d, hidden, layers, True, dropout)

    def forward(self, frames, pad):
        return self.gru(frames), pad


# ---------------------------------------------------------------- decoding helpers


def block_repeats(tokens: torch.Tensor, logp: torch.Tensor, n: int) -> torch.Tensor:
    """Forbid any token that would repeat an n-gram already in the row."""
    if n <= 0 or tokens.size(1) < n:
        return logp
    rows = tokens.tolist()
    for r, row in enumerate(rows):
        prefix = tuple(row[-(n - 1):]) if n > 1 else ()
        banned = [row[i + n - 1] for i in range(len(row) - n + 1)
                  if tuple(row[i:i + n - 1]) == prefix]
        if banned:
            logp[r, banned] = -1e9
    return logp


@torch.no_grad()
def beam_search(step, batch: int, device, bos, eos, pad, max_len, beam, no_repeat, alpha=1.0):
    """Batched beam search. step(tokens (B*k, L)) -> next-token logits (B*k, V).

    Returns per sentence the best ids (without BOS, up to EOS) and mean token log-probability."""
    k = beam
    tokens = torch.full((batch * k, 1), bos, dtype=torch.long, device=device)
    score = torch.zeros(batch, k, device=device)
    score[:, 1:] = -1e9  # all beams start identical; keep one
    done = torch.zeros(batch * k, dtype=torch.bool, device=device)
    for _ in range(max_len - 1):
        logp = step(tokens).float().log_softmax(-1)
        logp = block_repeats(tokens, logp, no_repeat)
        logp[done] = -1e9
        logp[done, pad] = 0.0  # finished beams only extend with free padding
        vocab = logp.size(-1)
        top, index = (score.view(-1, 1) + logp).view(batch, k * vocab).topk(k, dim=-1)
        origin = (torch.arange(batch, device=device)[:, None] * k + index // vocab).view(-1)
        token = (index % vocab).view(-1)
        tokens = torch.cat([tokens[origin], token[:, None]], dim=1)
        done = done[origin] | (token == eos)
        score = top
        if done.all():
            break
    lengths = (tokens[:, 1:] != pad).sum(1).clamp(min=1).view(batch, k).float()
    best = (score / lengths ** alpha).argmax(-1)
    chosen = torch.arange(batch, device=device) * k + best
    out, confidence = [], []
    for row, total, length in zip(tokens[chosen, 1:].tolist(), score[torch.arange(batch), best].tolist(),
                                  lengths[torch.arange(batch), best].tolist()):
        out.append(row[: row.index(eos)] if eos in row else [t for t in row if t != pad])
        confidence.append(math.exp(total / length))
    return out, confidence


# ---------------------------------------------------------------- models


class ScratchModel(nn.Module):
    """Pose encoder + word-level Transformer decoder trained from scratch (BASELINE's decoder)."""

    def __init__(self, encoder, itos, d, layers, heads, ff, dropout, max_tokens, smoothing,
                 rec=0.0, nce=0.0, ae=0.0, n_xy=0, rec_steps=32, ce=1.0):
        super().__init__()
        self.encoder, self.itos = encoder, itos
        self.words = {w: i for i, w in enumerate(itos)}
        self.max_tokens, self.smoothing = max_tokens, smoothing
        self.embed = nn.Embedding(len(itos), d, padding_idx=0)
        self.position = nn.Embedding(max_tokens, d)
        layer = nn.TransformerDecoderLayer(d, heads, ff, dropout, batch_first=True)
        self.decoder = nn.TransformerDecoder(layer, layers)
        self.head = nn.Linear(d, len(itos))
        # Auxiliary objectives (training only; translation never uses these modules).
        self.rec, self.nce, self.ae, self.n_xy, self.parts = rec, nce, ae, n_xy, {}
        self.ce = ce  # 0: contrastive-only pretraining (the decoder is not trained)
        if rec or nce:  # sentence encoder sharing the decoder's word and position embeddings
            self.text_encoder = nn.TransformerEncoder(
                nn.TransformerEncoderLayer(d, heads, ff, dropout, batch_first=True), 2)
        if rec or ae:  # pose trajectory decoder: rec_steps learned queries read text or video
            self.query = nn.Parameter(torch.randn(1, rec_steps, d) * 0.02)
            self.pose_decoder = nn.TransformerDecoder(
                nn.TransformerDecoderLayer(d, heads, ff, dropout, batch_first=True), 2)
            self.pose_head = nn.Linear(d, n_xy)
        if nce:  # shared latent space for clip and sentence
            self.to_latent_pose, self.to_latent_text = nn.Linear(d, d), nn.Linear(d, d)

    def auxiliary(self, frames, pad, tokens, memory, mpad):
        """Text->pose reconstruction, pose autoencoding and clip/sentence contrastive alignment."""
        b, total = frames.size(0), 0.0
        if self.rec or self.nce:
            text_pad = tokens == 0
            x = self.embed(tokens) + self.position(torch.arange(tokens.size(1), device=tokens.device))
            text = self.text_encoder(x, src_key_padding_mask=text_pad)  # (B, L, D)
        if self.rec or self.ae:
            # target: the clip's keypoint trajectory resampled to a fixed number of steps, so
            # the decoder predicts the shape of the signing rather than its exact timing
            lengths = (~pad).sum(1)
            steps = self.query.size(1)
            index = (torch.linspace(0, 1, steps, device=frames.device)[None]
                     * (lengths[:, None] - 1)).round().long()
            target = frames[..., :self.n_xy].gather(1, index[..., None].expand(-1, -1, self.n_xy))
            query = self.query.expand(b, -1, -1)
            if self.rec:
                pred = self.pose_head(self.pose_decoder(query, text, memory_key_padding_mask=text_pad))
                part = F.mse_loss(pred.float(), target.float())
                self.parts["rec"] = part.item()
                total = total + self.rec * part
            if self.ae:
                pred = self.pose_head(self.pose_decoder(query, memory, memory_key_padding_mask=mpad))
                part = F.mse_loss(pred.float(), target.float())
                self.parts["ae"] = part.item()
                total = total + self.ae * part
        if self.nce and b > 1:
            def pool(states, padding):
                keep = (~padding).unsqueeze(-1).float()
                return (states * keep).sum(1) / keep.sum(1).clamp(min=1)
            v = F.normalize(self.to_latent_pose(pool(memory, mpad)), dim=-1)
            t = F.normalize(self.to_latent_text(pool(text, text_pad)), dim=-1)
            logits = v @ t.T / 0.07
            labels = torch.arange(b, device=frames.device)
            part = (F.cross_entropy(logits.float(), labels) + F.cross_entropy(logits.T.float(), labels)) / 2
            self.parts["nce"] = part.item()
            total = total + self.nce * part
        return total

    def ids(self, references, device):
        rows = [[self.words[BOS]] + [self.words.get(w, self.words[UNK]) for w in r.split()]
                for r in references]
        rows = [torch.tensor(r[: self.max_tokens - 1] + [self.words[EOS]]) for r in rows]
        return nn.utils.rnn.pad_sequence(rows, batch_first=True, padding_value=0).to(device)

    def logits(self, tokens, memory, pad):
        n = tokens.size(1)
        x = self.embed(tokens) + self.position(torch.arange(n, device=tokens.device))
        causal = torch.triu(torch.ones(n, n, dtype=torch.bool, device=tokens.device), diagonal=1)
        return self.head(self.decoder(x, memory, tgt_mask=causal, tgt_key_padding_mask=tokens == 0,
                                      memory_key_padding_mask=pad))

    def loss(self, frames, pad, references):
        tokens = self.ids(references, frames.device)
        memory, mpad = self.encoder(frames, pad)
        out = self.logits(tokens[:, :-1], memory, mpad)
        loss = F.cross_entropy(out.reshape(-1, out.size(-1)), tokens[:, 1:].reshape(-1),
                               ignore_index=0, label_smoothing=self.smoothing)
        self.parts = {"ce": loss.item()}
        if self.training and (self.rec or self.nce or self.ae):
            loss = self.ce * loss + self.auxiliary(frames, pad, tokens, memory, mpad)
        return loss

    @torch.no_grad()
    def encode(self, frames, pad):
        return self.encoder(frames, pad)

    @torch.no_grad()
    def score(self, encoded, references):
        """Total log p(reference | clip) for one encoded clip against many references."""
        memory, mpad = encoded
        n = len(references)
        tokens = self.ids(references, memory.device)
        memory, mpad = memory.expand(n, -1, -1), mpad.expand(n, -1)
        logp = self.logits(tokens[:, :-1], memory, mpad).float().log_softmax(-1)
        target = tokens[:, 1:]
        picked = logp.gather(-1, target[..., None])[..., 0]
        return (picked * (target != 0)).sum(1)

    @torch.no_grad()
    def translate(self, frames, pad, beam, no_repeat):
        memory, mpad = self.encoder(frames, pad)
        memory, mpad = memory.repeat_interleave(beam, 0), mpad.repeat_interleave(beam, 0)
        ids, confidence = beam_search(lambda t: self.logits(t, memory, mpad)[:, -1], frames.size(0),
                                      frames.device, self.words[BOS], self.words[EOS], 0,
                                      self.max_tokens, beam, no_repeat)
        return [" ".join(self.itos[i] for i in row) for row in ids], confidence


class PretrainedModel(nn.Module):
    """Pose embeddings fed as input embeddings to a pretrained seq2seq model (YouTube-ASL style)."""

    def __init__(self, in_dim, name, dropout, max_tokens, smoothing, encoder=None):
        super().__init__()
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(name)
        d = self.model.config.d_model
        self.encoder = encoder  # optional pose encoder in front (outputs width d)
        self.proj = nn.Sequential(nn.Linear(in_dim, d), nn.GELU(), nn.Dropout(dropout),
                                  nn.Linear(d, d))
        self.max_tokens, self.smoothing = max_tokens, smoothing

    def embed(self, frames, pad):
        if self.encoder is not None:
            return self.encoder(frames, pad)
        return self.proj(frames), pad

    def loss(self, frames, pad, references):
        x, mpad = self.embed(frames, pad)
        labels = self.tokenizer(references, padding=True, truncation=True,
                                max_length=self.max_tokens, return_tensors="pt").input_ids
        labels = labels.to(frames.device).masked_fill(labels.to(frames.device) ==
                                                      self.tokenizer.pad_token_id, -100)
        out = self.model(inputs_embeds=x, attention_mask=(~mpad).long(), labels=labels)
        return F.cross_entropy(out.logits.float().reshape(-1, out.logits.size(-1)),
                               labels.reshape(-1), ignore_index=-100, label_smoothing=self.smoothing)

    @torch.no_grad()
    def encode(self, frames, pad):
        x, mpad = self.embed(frames, pad)
        mask = (~mpad).long()
        return self.model.get_encoder()(inputs_embeds=x, attention_mask=mask).last_hidden_state, mask

    @torch.no_grad()
    def score(self, encoded, references):
        """Total log p(reference | clip) for one encoded clip against many references."""
        from transformers.modeling_outputs import BaseModelOutput

        hidden, mask = encoded
        n = len(references)
        labels = self.tokenizer(references, padding=True, truncation=True,
                                max_length=self.max_tokens, return_tensors="pt").input_ids.to(hidden.device)
        labels = labels.masked_fill(labels == self.tokenizer.pad_token_id, -100)
        logits = self.model(encoder_outputs=BaseModelOutput(last_hidden_state=hidden.expand(n, -1, -1)),
                            attention_mask=mask.expand(n, -1), labels=labels).logits
        logp = logits.float().log_softmax(-1).gather(-1, labels.clamp(min=0)[..., None])[..., 0]
        return (logp * (labels != -100)).sum(1)

    @torch.no_grad()
    def translate(self, frames, pad, beam, no_repeat):
        x, mpad = self.embed(frames, pad)
        mask = (~mpad).long()
        out = self.model.generate(inputs_embeds=x, attention_mask=mask, num_beams=beam,
                                  no_repeat_ngram_size=no_repeat, max_new_tokens=self.max_tokens,
                                  early_stopping=True)
        texts = self.tokenizer.batch_decode(out, skip_special_tokens=True)
        # confidence = exp(mean log-probability of the generated tokens), as in BASELINE
        labels = out[:, 1:].masked_fill(out[:, 1:] == self.tokenizer.pad_token_id, -100)
        logits = self.model(inputs_embeds=x, attention_mask=mask, labels=labels).logits.float()
        logp = logits.log_softmax(-1).gather(-1, labels.clamp(min=0)[..., None])[..., 0]
        valid = labels != -100
        confidence = ((logp * valid).sum(1) / valid.sum(1).clamp(min=1)).exp().tolist()
        return [" ".join(tokenize(t)) for t in texts], confidence


# ---------------------------------------------------------------- train and evaluate


def evaluate(model, loader, device, beam, no_repeat, bf16):
    model.eval()
    hypotheses, references, confidences, losses = [], [], [], []
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
        for frames, pad, refs in loader:
            frames, pad = frames.to(device), pad.to(device)
            losses.append(model.loss(frames, pad, refs).item())
            hyps, conf = model.translate(frames, pad, beam, no_repeat)
            hypotheses += hyps
            confidences += conf
            references += refs
    return {"bleu": round(sacrebleu.corpus_bleu(hypotheses, [references]).score, 2),
            "chrf": round(sacrebleu.corpus_chrf(hypotheses, [references]).score, 2),
            "bleu1": round(sacrebleu.metrics.BLEU(max_ngram_order=1).corpus_score(
                hypotheses, [references]).score, 2),
            "loss": round(float(np.mean(losses)), 4),
            "confidence": round(float(np.mean(confidences)), 4),
            "distinct": round(len(set(hypotheses)) / max(1, len(hypotheses)), 3),
            "examples": list(zip(references[:5], hypotheses[:5]))}


def build(args, in_dim, itos):
    if args.encoder == "gru":
        encoder = GRUEncoder(in_dim, args.d_model, args.gru_hidden, args.enc_layers, args.dropout)
    else:
        encoder = TransformerPoseEncoder(in_dim, args.d_model, args.enc_layers, args.heads, args.ff,
                                         args.dropout, args.latent if args.encoder == "mla" else None)
    if args.decoder == "scratch":
        # coordinates come first in each frame, then detection flags (3 for MediaPipe, else one
        # per point), so the number of x/y values follows from the input width
        mediapipe_layout = args.source == "mediapipe" or getattr(args, "layout", None) == "mediapipe"
        n_xy = in_dim - 3 if mediapipe_layout else in_dim * 2 // 3
        return ScratchModel(encoder, itos, args.d_model, args.dec_layers, args.heads, args.ff,
                            args.dropout, args.max_tokens, args.label_smoothing,
                            rec=getattr(args, "rec", 0.0), nce=getattr(args, "nce", 0.0),
                            ae=getattr(args, "ae", 0.0), n_xy=n_xy, ce=getattr(args, "ce", 1.0))
    return PretrainedModel(in_dim, args.pretrained, args.dropout, args.max_tokens,
                           args.label_smoothing, encoder if args.hf_encoder_in_front else None)


def load_data(args, data: dict, which=("train", "val")) -> tuple[dict, Path]:
    """Items for each requested split, and the vocabulary file.

    --data sports: the sports subset of --source. --data full: every How2Sign train sentence with
    OpenPose keypoints, with val restricted to the sports val sentences they cover (same
    references as the sports runs); --layout mediapipe maps them into MediaPipe's layout.
    """
    layout = getattr(args, "layout", None)
    _, vocab_path, root, sentences = ensure_sports(data, "mediapipe" if args.data == "full"
                                                   else args.source)
    if args.data == "full" or getattr(args, "vocab", "auto") == "openpose":
        vocab_path = data["processed"] / "splits" / "vocab_openpose.txt"
    out = {}
    if args.data == "full":
        sports_val = set(sentences) & set((data["processed"] / "sports" / "splits" / "val.txt")
                                          .read_text().split())
        for split in ("train", "val"):
            df = load_annotations(data, split)
            sentences.update(zip(df["SENTENCE_NAME"], df["SENTENCE"]))
        root = data["processed"] / folder("openpose")
        if "train" in which:
            out["train"] = load_poses(root / "train", sentences, "openpose", layout)
        if "val" in which:
            out["val"] = load_poses(root / "val", {k: sentences[k] for k in sports_val},
                                    "openpose", layout)
        return out, vocab_path
    for split in which:
        directory = ensure_test(data, args.source) if split == "test" else root / split
        out[split] = load_poses(directory, sentences, args.source)
    return out, vocab_path


def run(args):
    cfg = load_config("BASELINE")
    data = cfg["data"]
    set_seed(args.seed)
    device = torch.device(args.device)
    started = time.time()
    splits, vocab_path = load_data(args, data, ("train", "val", "test") if args.test
                                   else ("train", "val"))
    itos = [PAD, BOS, EOS, UNK] + vocab_path.read_text().split()
    rng = np.random.default_rng(args.seed)
    loaders = {s: DataLoader(PoseDataset(items, args.max_frames, args.augment and s == "train", rng),
                             batch_size=args.batch if s == "train" else 32, shuffle=s == "train",
                             generator=torch.Generator().manual_seed(args.seed), collate_fn=collate)
               for s, items in splits.items()}
    in_dim = loaders["train"].dataset[0][0].shape[1]
    model = build(args, in_dim, itos).to(device)
    if args.init:  # e.g. contrastive pretraining on the full set; same vocab and layout needed
        state = torch.load(args.init, map_location="cpu")
        own = model.state_dict()
        usable = {k: v for k, v in state.items() if k in own and own[k].shape == v.shape}
        model.load_state_dict(usable, strict=False)
        skipped = sorted(set(state) - set(usable))
        print(f"initialized {len(usable)}/{len(own)} tensors from {args.init}"
              + (f"; skipped {len(skipped)}, e.g. {skipped[:3]}" if skipped else ""), flush=True)
    params = sum(p.numel() for p in model.parameters())
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.wd)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(1.0, (s + 1) / args.warmup))
    bf16 = args.decoder == "hf"
    print(f"{args.name}: {len(splits['train'])} train / {len(splits['val'])} val, "
          f"{params / 1e6:.1f}M params, in_dim {in_dim}, on {device}", flush=True)

    best = {"score": -math.inf, "epoch": 0, "state": None, "metrics": None}
    fallback = dict(best)
    epoch = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        total, parts = 0.0, {}
        for frames, pad, refs in loaders["train"]:
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
                loss = model.loss(frames.to(device), pad.to(device), refs)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            schedule.step()
            total += loss.item()
            for key, value in getattr(model, "parts", {}).items():
                parts[key] = parts.get(key, 0.0) + value
        line = f"epoch {epoch}: train loss {total / len(loaders['train']):.3f}"
        if len(parts) > 1:  # show each objective when auxiliary losses are on
            line += " (" + " ".join(f"{k} {v / len(loaders['train']):.3f}" for k, v in parts.items()) + ")"
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            m = evaluate(model, loaders["val"], device, 1, args.no_repeat, bf16)
            if args.select == "last":  # pretraining: keep the final weights, no early stop
                line += (f" | val loss {m['loss']:.3f} BLEU {m['bleu']:.2f} "
                         f"distinct {m['distinct']:.2f}")
                if epoch == args.epochs:
                    best = {"score": 0.0, "epoch": epoch, "metrics": m, "state": {
                        k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
                print(line, flush=True)
                continue
            score = m["bleu"] if args.select == "bleu" else -m["loss"]
            # A collapsed checkpoint (nearly the same sentence for every clip) can win on BLEU;
            # with --min_distinct it is only kept as a fallback if nothing else qualifies.
            snapshot = None
            if m["distinct"] >= args.min_distinct and score > best["score"]:
                snapshot = best = {"score": score, "epoch": epoch, "metrics": m, "state": None}
            elif best["state"] is None and score > fallback["score"]:
                snapshot = fallback = {"score": score, "epoch": epoch, "metrics": m, "state": None}
            if snapshot is not None:
                snapshot["state"] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            current = best if best["state"] is not None else fallback
            line += (f" | val loss {m['loss']:.3f} BLEU {m['bleu']:.2f} chrF {m['chrf']:.1f} "
                     f"distinct {m['distinct']:.2f} (best @ {current['epoch']})")
            if epoch - current["epoch"] >= args.patience:
                print(line, flush=True)
                print(f"early stop at epoch {epoch}", flush=True)
                break
        print(line, flush=True)

    if best["state"] is None:
        print(f"no checkpoint reached {args.min_distinct:.0%} distinct outputs; using best BLEU",
              flush=True)
        best = fallback
    model.load_state_dict(best["state"])
    final = evaluate(model, loaders["val"], device, args.beam, args.no_repeat, bf16)
    test = (evaluate(model, loaders["test"], device, args.beam, args.no_repeat, bf16)
            if args.test else None)
    run_dir = REPO_ROOT / "models" / "research" / args.name / args.source / f"seed_{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.save(best["state"], run_dir / "research.pt")
    result = {"time": datetime.now(UTC).isoformat(timespec="seconds"), "name": args.name,
              "source": args.source, "seed": args.seed, "params_m": round(params / 1e6, 2),
              "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
              "n_train": len(splits["train"]), "n_val": len(splits["val"]),
              "best_epoch": best["epoch"], "epochs_run": epoch,
              "val_greedy": {k: v for k, v in best["metrics"].items() if k != "examples"},
              "val": {k: v for k, v in final.items() if k != "examples"},
              "test": {k: v for k, v in test.items() if k != "examples"} if test else None,
              "examples": final["examples"], "commit": git("rev-parse", "HEAD"),
              "minutes": round((time.time() - started) / 60, 2)}
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "results.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(result) + "\n")
    print(f"RESULT {args.name} {args.source} seed {args.seed}: val BLEU {final['bleu']:.2f} "
          f"chrF {final['chrf']:.1f} BLEU-1 {final['bleu1']:.1f} (greedy {best['metrics']['bleu']:.2f}, "
          f"best epoch {best['epoch']})" + (f" | TEST BLEU {test['bleu']:.2f} chrF {test['chrf']:.1f}"
                                            if test else ""), flush=True)
    for ref, hyp in final["examples"][:3]:
        print(f"  ref: {ref}\n  hyp: {hyp}", flush=True)
    leaderboard()


@torch.no_grad()
def retrieval(model, items, max_frames: int, device, bf16: bool, chunk: int = 160) -> dict:
    """Does the model tie video to text? Score every (clip, sentence) pair by log p(sentence | clip),
    subtract each sentence's mean score over all clips (cancels how generic the sentence is), and
    rank the true sentence among all val sentences for each clip. Chance top-1 is 1 / n."""
    model.eval()
    dataset = PoseDataset(items, max_frames, False, None)
    references = [r for _, _, r in items]
    n = len(items)
    scores = np.zeros((n, n), dtype=np.float64)  # [clip, sentence]
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
        for i in range(n):
            frames = torch.from_numpy(dataset[i][0])[None].to(device)
            encoded = model.encode(frames, torch.zeros(frames.shape[:2], dtype=torch.bool,
                                                       device=device))
            for start in range(0, n, chunk):
                refs = references[start:start + chunk]
                scores[i, start:start + len(refs)] = model.score(encoded, refs).float().cpu().numpy()
    adjusted = scores - scores.mean(axis=0, keepdims=True)
    ranks = np.array([(adjusted[i] > adjusted[i, i]).sum() + 1 for i in range(n)])
    return {"n": n, "top1": round(float((ranks <= 1).mean() * 100), 2),
            "top5": round(float((ranks <= 5).mean() * 100), 2),
            "top10": round(float((ranks <= 10).mean() * 100), 2),
            "median_rank": int(np.median(ranks)),
            "chance_top1": round(100 / n, 2), "chance_top10": round(1000 / n, 2)}


def checkpoint_path(name: str, source: str, seed: int) -> Path:
    """Research weights are research.pt (a bare state_dict); model.pt is left to demo-format
    checkpoints (models/export.py), which the demo's newest-checkpoint lookup picks up."""
    folder_ = REPO_ROOT / "models" / "research" / name / source / f"seed_{seed}"
    return folder_ / "research.pt" if (folder_ / "research.pt").exists() else folder_ / "model.pt"


def retrieval_for(name: str, source: str, seed: int = 0) -> dict:
    """Rebuild a finished run from its logged arguments and checkpoint, then run retrieval."""
    rows = [json.loads(line) for line in (OUT / "results.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()]
    row = next(r for r in reversed(rows) if r["name"] == name and r["source"] == source
               and r["seed"] == seed)
    args = argparse.Namespace(**{"data": "sports", **row["args"]})  # early runs predate --data
    data = load_config("BASELINE")["data"]
    splits, vocab_path = load_data(args, data, ("val",))
    items = splits["val"]
    itos = [PAD, BOS, EOS, UNK] + vocab_path.read_text().split()
    in_dim = PoseDataset(items, args.max_frames, False, None)[0][0].shape[1]
    device = torch.device("cuda")
    model = build(args, in_dim, itos).to(device)
    path = checkpoint_path(name, source, seed)
    model.load_state_dict(torch.load(path, map_location=device))
    out = retrieval(model, items, args.max_frames, device, args.decoder == "hf")
    out.update(name=name, source=source, seed=seed)
    with open(OUT / "retrieval.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(out) + "\n")
    return out


def leaderboard() -> None:
    """Rewrite reports/research/leaderboard.md: one row per run name, mean over seeds/sources."""
    path = OUT / "results.jsonl"
    if not path.exists():
        return
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    groups: dict[tuple, list] = {}
    for r in rows:
        groups.setdefault((r["name"], r["source"]), []).append(r)
    lines = ["# Research leaderboard (sports subset, val split)", "",
             (f"Updated {datetime.now():%Y-%m-%d %H:%M}. Val BLEU with the run's final decoding; "
              "checkpoint chosen on val, so val is optimistic."), "",
             "| Run | Source | Seeds | Val BLEU | chrF | BLEU-1 | Greedy BLEU | Distinct | Best ep | Params | Min |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]

    def stat(rs, key, sub="val"):
        values = np.array([r[sub][key] for r in rs])
        return f"{values.mean():.2f}" + (f" ± {values.std():.2f}" if len(values) > 1 else "")

    ranked = sorted(groups.items(), key=lambda kv: -np.mean([r["val"]["bleu"] for r in kv[1]]))
    for (name, source), rs in ranked:
        lines.append(f"| {name} | {source} | {len(rs)} | {stat(rs, 'bleu')} | {stat(rs, 'chrf')} | "
                     f"{stat(rs, 'bleu1')} | {stat(rs, 'bleu', 'val_greedy')} | {stat(rs, 'distinct')} | "
                     f"{np.mean([r['best_epoch'] for r in rs]):.0f} | {rs[0]['params_m']}M | "
                     f"{np.mean([r['minutes'] for r in rs]):.1f} |")
    (OUT / "leaderboard.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--leaderboard", action="store_true", help="only rewrite the leaderboard")
    p.add_argument("--retrieval", action="store_true",
                   help="score retrieval for the finished run --name/--source/--seed")
    p.add_argument("--name", default="run")
    p.add_argument("--source", default="mediapipe",
                   choices=["mediapipe", "vitpose", "rtmw", "dwpose", "openpose"])
    p.add_argument("--data", default="sports", choices=["sports", "full"],
                   help="full: train on all How2Sign OpenPose sentences (needs --source openpose)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--encoder", default="gru", choices=["gru", "transformer", "mla"])
    p.add_argument("--decoder", default="scratch", choices=["scratch", "hf"])
    p.add_argument("--pretrained", default="t5-small")
    p.add_argument("--hf_encoder_in_front", action="store_true",
                   help="run --encoder before the pretrained model instead of a linear projection")
    p.add_argument("--d_model", type=int, default=256)
    p.add_argument("--gru_hidden", type=int, default=128)
    p.add_argument("--enc_layers", type=int, default=2)
    p.add_argument("--dec_layers", type=int, default=3)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--ff", type=int, default=512)
    p.add_argument("--latent", type=int, default=64, help="MLA latent width")
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--label_smoothing", type=float, default=0.1)
    p.add_argument("--augment", action="store_true")
    p.add_argument("--rec", type=float, default=0.0,
                   help="weight of text->pose reconstruction (pose trajectory decoded from the sentence)")
    p.add_argument("--nce", type=float, default=0.0,
                   help="weight of clip/sentence contrastive alignment in a shared latent space")
    p.add_argument("--ae", type=float, default=0.0,
                   help="weight of pose autoencoding (trajectory decoded from the video encoding)")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--wd", type=float, default=0.01)
    p.add_argument("--warmup", type=int, default=200, help="linear warmup steps")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--eval_every", type=int, default=5)
    p.add_argument("--patience", type=int, default=30)
    p.add_argument("--select", default="bleu", choices=["bleu", "loss", "last"],
                   help="last: keep the final epoch (pretraining)")
    p.add_argument("--layout", default=None, choices=["mediapipe"],
                   help="with --data full: map OpenPose into MediaPipe's 49-point layout at 12 fps")
    p.add_argument("--vocab", default="auto", choices=["auto", "openpose"],
                   help="openpose: the full-set vocabulary (needed to fine-tune a full-set pretrain)")
    p.add_argument("--ce", type=float, default=1.0,
                   help="weight of the translation loss when auxiliary losses are on (0: pretrain "
                        "the encoders contrastively only)")
    p.add_argument("--init", type=Path, default=None,
                   help="start from these research weights (same vocab and layout)")
    p.add_argument("--min_distinct", type=float, default=0.0,
                   help="only select checkpoints whose val outputs are at least this share distinct")
    p.add_argument("--max_frames", type=int, default=300)
    p.add_argument("--max_tokens", type=int, default=64)
    p.add_argument("--beam", type=int, default=1)
    p.add_argument("--no_repeat", type=int, default=0)
    p.add_argument("--test", action="store_true", help="also score the selected checkpoint on test")
    args = p.parse_args()
    if (args.data == "full") != (args.source == "openpose") or (args.data == "full" and args.test):
        p.error("--data full goes with --source openpose (and has no test split)")
    if args.retrieval:
        print(json.dumps(retrieval_for(args.name, args.source, args.seed)))
        return
    if args.leaderboard:
        leaderboard()
        print((OUT / "leaderboard.md").read_text(encoding="utf-8"))
        return
    run(args)


if __name__ == "__main__":
    main()
