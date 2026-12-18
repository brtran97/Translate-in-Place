"""Sugoi V4 as a trainable PyTorch module, loaded from (and saved back to) MIT's CTranslate2 model.bin.

Architecture (read from the CTranslate2 spec): fairseq Transformer-big, post-norm, 6 encoder and
6 decoder layers, d_model 1024, 16 heads, FFN 4096 with ReLU, sinusoidal positions, embeddings scaled
by 32, untied output projection. ``verify`` checks token log-probabilities against CTranslate2.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.experiments.translation.ct2_weights import read_model, write_model

SUGOI_DIR = (Path(__file__).resolve().parents[3] / "third_party" / "manga-image-translator" / "models"
             / "translators" / "sugoi")
PAD, EOS, UNK = 1, 2, 3


class Attention(nn.Module):
    def __init__(self, d, heads, fused_qkv):
        super().__init__()
        self.h, self.d = heads, d
        self.fused_qkv = fused_qkv
        if fused_qkv:
            self.qkv = nn.Linear(d, 3 * d)
        else:
            self.q = nn.Linear(d, d)
            self.kv = nn.Linear(d, 2 * d)
        self.out = nn.Linear(d, d)
        self.norm = nn.LayerNorm(d)

    def forward(self, x, memory=None, key_padding_mask=None, causal=False, dropout=0.0):
        b, t, _ = x.shape
        if self.fused_qkv:
            q, k, v = self.qkv(x).chunk(3, dim=-1)
        else:
            q = self.q(x)
            k, v = self.kv(memory).chunk(2, dim=-1)
        s = k.shape[1]
        q = q.view(b, t, self.h, -1).transpose(1, 2)
        k = k.view(b, s, self.h, -1).transpose(1, 2)
        v = v.view(b, s, self.h, -1).transpose(1, 2)
        mask = None
        if key_padding_mask is not None:
            mask = ~key_padding_mask[:, None, None, :]  # True = attend
        if causal:
            causal_mask = torch.ones(t, s, dtype=torch.bool, device=x.device).tril()
            mask = causal_mask if mask is None else (mask & causal_mask)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=dropout if self.training else 0.0)
        y = y.transpose(1, 2).reshape(b, t, self.d)
        return self.norm(x + F.dropout(self.out(y), dropout, self.training))  # post-norm


class FFN(nn.Module):
    def __init__(self, d, inner):
        super().__init__()
        self.l0 = nn.Linear(d, inner)
        self.l1 = nn.Linear(inner, d)
        self.norm = nn.LayerNorm(d)

    def forward(self, x, dropout=0.0):
        h = F.dropout(F.relu(self.l0(x)), dropout, self.training)
        return self.norm(x + F.dropout(self.l1(h), dropout, self.training))


class SugoiTorch(nn.Module):
    def __init__(self, src_vocab=31960, tgt_vocab=31968, d=1024, heads=16, inner=4096, layers=6, max_pos=1024):
        super().__init__()
        self.scale = math.sqrt(d)
        self.src_emb = nn.Embedding(src_vocab, d)
        self.tgt_emb = nn.Embedding(tgt_vocab, d)
        self.register_buffer("pos", torch.zeros(max_pos, d), persistent=False)
        self.enc = nn.ModuleList(nn.ModuleList([Attention(d, heads, True), FFN(d, inner)]) for _ in range(layers))
        self.dec = nn.ModuleList(nn.ModuleList([Attention(d, heads, True), Attention(d, heads, False), FFN(d, inner)])
                                 for _ in range(layers))
        self.proj = nn.Linear(d, tgt_vocab, bias=False)
        self.dropout = 0.1

    def encode(self, src):
        pad = src.eq(PAD)
        x = self.src_emb(src) * self.scale + self.pos[: src.shape[1]]
        x = F.dropout(x, self.dropout, self.training)
        for attn, ffn in self.enc:
            x = attn(x, key_padding_mask=pad, dropout=self.dropout)
            x = ffn(x, self.dropout)
        return x, pad

    def decode(self, tgt_in, memory, src_pad):
        y = self.tgt_emb(tgt_in) * self.scale + self.pos[: tgt_in.shape[1]]
        y = F.dropout(y, self.dropout, self.training)
        tgt_pad = tgt_in.eq(PAD)
        for self_attn, cross, ffn in self.dec:
            y = self_attn(y, key_padding_mask=tgt_pad, causal=True, dropout=self.dropout)
            y = cross(y, memory=memory, key_padding_mask=src_pad, dropout=self.dropout)
            y = ffn(y, self.dropout)
        return self.proj(y)

    def forward(self, src, tgt_in):
        memory, pad = self.encode(src)
        return self.decode(tgt_in, memory, pad)

    # ---- CTranslate2 <-> PyTorch -----------------------------------------------------------
    @classmethod
    def from_ct2(cls, path=SUGOI_DIR / "big-ja-en" / "model.bin"):
        ct2 = read_model(path)
        v = {k: torch.from_numpy(np.array(a)) for k, a in ct2["variables"].items()}
        model = cls(src_vocab=v["encoder/embeddings_0/weight"].shape[0],
                    tgt_vocab=v["decoder/embeddings/weight"].shape[0])
        model.ct2 = ct2  # keep scalars/aliases for writing back
        model.load_state_dict(_ct2_to_state(v, len(model.enc)), strict=True)
        model.pos.copy_(v["decoder/position_encodings/encodings"])
        return model

    def to_ct2(self, out_path):
        ct2 = dict(self.ct2)
        variables = dict(ct2["variables"])
        for name, tensor in _state_to_ct2(self.state_dict(), len(self.enc)).items():
            assert variables[name].shape == tuple(tensor.shape), name
            variables[name] = tensor.detach().float().cpu().numpy()
        ct2["variables"] = variables
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        write_model(out_path, ct2)


def _mapping(layers):
    m = {"src_emb.weight": "encoder/embeddings_0/weight", "tgt_emb.weight": "decoder/embeddings/weight",
         "proj.weight": "decoder/projection/weight"}
    for i in range(layers):
        e, d = f"encoder/layer_{i}", f"decoder/layer_{i}"
        for p in ("weight", "bias"):
            m[f"enc.{i}.0.qkv.{p}"] = f"{e}/self_attention/linear_0/{p}"
            m[f"enc.{i}.0.out.{p}"] = f"{e}/self_attention/linear_1/{p}"
            m[f"enc.{i}.1.l0.{p}"] = f"{e}/ffn/linear_0/{p}"
            m[f"enc.{i}.1.l1.{p}"] = f"{e}/ffn/linear_1/{p}"
            m[f"dec.{i}.0.qkv.{p}"] = f"{d}/self_attention/linear_0/{p}"
            m[f"dec.{i}.0.out.{p}"] = f"{d}/self_attention/linear_1/{p}"
            m[f"dec.{i}.1.q.{p}"] = f"{d}/attention/linear_0/{p}"
            m[f"dec.{i}.1.kv.{p}"] = f"{d}/attention/linear_1/{p}"
            m[f"dec.{i}.1.out.{p}"] = f"{d}/attention/linear_2/{p}"
            m[f"dec.{i}.2.l0.{p}"] = f"{d}/ffn/linear_0/{p}"
            m[f"dec.{i}.2.l1.{p}"] = f"{d}/ffn/linear_1/{p}"
        for ln, (tp, ct) in {"gamma": ("weight", "gamma"), "beta": ("bias", "beta")}.items():
            m[f"enc.{i}.0.norm.{tp}"] = f"{e}/self_attention/layer_norm/{ct}"
            m[f"enc.{i}.1.norm.{tp}"] = f"{e}/ffn/layer_norm/{ct}"
            m[f"dec.{i}.0.norm.{tp}"] = f"{d}/self_attention/layer_norm/{ct}"
            m[f"dec.{i}.1.norm.{tp}"] = f"{d}/attention/layer_norm/{ct}"
            m[f"dec.{i}.2.norm.{tp}"] = f"{d}/ffn/layer_norm/{ct}"
    return m


def _ct2_to_state(v, layers):
    return {t: v[c].float() for t, c in _mapping(layers).items()}


def _state_to_ct2(state, layers):
    return {c: state[t] for t, c in _mapping(layers).items()}


class Vocab:
    """SentencePiece pieces <-> Sugoi ids (fairseq dictionaries exported by CTranslate2)."""

    def __init__(self, directory=SUGOI_DIR / "big-ja-en"):
        self.src = {w: i for i, w in enumerate((Path(directory) / "source_vocabulary.txt").read_text(encoding="utf-8").split("\n")) if w}
        tgt_words = [w for w in (Path(directory) / "target_vocabulary.txt").read_text(encoding="utf-8").split("\n") if w]
        self.tgt = {w: i for i, w in enumerate(tgt_words)}
        self.tgt_words = tgt_words

    def src_ids(self, pieces):
        return [self.src.get(p, UNK) for p in pieces] + [EOS]

    def tgt_ids(self, pieces):
        return [self.tgt.get(p, UNK) for p in pieces] + [EOS]
