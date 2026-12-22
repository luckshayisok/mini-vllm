"""Qwen2 / Llama-style decoder written from scratch in PyTorch.

The model never knows how attention is stored: every forward pass gets an
"attention context" object (see attention.py) that owns the KV cache layout.
That lets the same weights run as:
  * a naive no-cache loop             (Phase 1)
  * a contiguous per-request KV cache (Phase 2 / 3)
  * a paged KV cache                  (Phase 4 / 5)

Numerics deliberately mirror Hugging Face transformers (RMSNorm in fp32, RoPE
tables in fp32 then cast, SDPA attention) so greedy output can be checked
token-for-token against the reference implementation.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    rms_norm_eps: float
    rope_theta: float
    max_position_embeddings: int
    tie_word_embeddings: bool
    attention_bias: bool = True  # Qwen2 has q/k/v bias, Llama does not

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @classmethod
    def from_pretrained(cls, model_dir: str) -> "ModelConfig":
        with open(os.path.join(model_dir, "config.json")) as f:
            c = json.load(f)
        arch = (c.get("architectures") or [""])[0]
        return cls(
            vocab_size=c["vocab_size"],
            hidden_size=c["hidden_size"],
            intermediate_size=c["intermediate_size"],
            num_hidden_layers=c["num_hidden_layers"],
            num_attention_heads=c["num_attention_heads"],
            num_key_value_heads=c.get("num_key_value_heads", c["num_attention_heads"]),
            rms_norm_eps=c.get("rms_norm_eps", 1e-6),
            rope_theta=c.get("rope_theta", 10000.0),
            max_position_embeddings=c.get("max_position_embeddings", 32768),
            tie_word_embeddings=c.get("tie_word_embeddings", False),
            attention_bias=c.get("attention_bias", "Qwen2" in arch),
        )

    def kv_bytes_per_token(self, dtype: torch.dtype) -> int:
        # 2 (K and V) x layers x kv_heads x head_dim x bytes
        return 2 * self.num_hidden_layers * self.num_key_value_heads * self.head_dim * torch.finfo(dtype).bits // 8


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        h = x.to(torch.float32)
        var = h.pow(2).mean(-1, keepdim=True)
        h = h * torch.rsqrt(var + self.eps)
        return self.weight * h.to(dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [T, heads, head_dim]; cos/sin: [T, 1, head_dim]
    return (x * cos) + (rotate_half(x) * sin)


class RotaryTable(nn.Module):
    """Precomputed cos/sin for every position (fp32 math, like HF, then cast)."""

    def __init__(self, head_dim: int, theta: float, max_pos: int):
        super().__init__()
        # Computed on CPU exactly as HF does, so the fp32 values are bit-identical.
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.int64).float() / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.max_pos = max_pos
        self.cos: torch.Tensor | None = None
        self.sin: torch.Tensor | None = None

    def build(self, device, dtype):
        pos = torch.arange(self.max_pos, device=device, dtype=torch.float32)
        freqs = pos[:, None] * self.inv_freq.to(device)[None, :]
        emb = torch.cat((freqs, freqs), dim=-1)
        self.cos = emb.cos().to(dtype)
        self.sin = emb.sin().to(dtype)

    def forward(self, positions: torch.Tensor):
        return self.cos[positions].unsqueeze(1), self.sin[positions].unsqueeze(1)


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.n_heads = cfg.num_attention_heads
        self.n_kv = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        b = cfg.attention_bias
        self.q_proj = nn.Linear(cfg.hidden_size, self.n_heads * self.head_dim, bias=b)
        self.k_proj = nn.Linear(cfg.hidden_size, self.n_kv * self.head_dim, bias=b)
        self.v_proj = nn.Linear(cfg.hidden_size, self.n_kv * self.head_dim, bias=b)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, cfg.hidden_size, bias=False)

    def forward(self, x, cos, sin, ctx):
        T = x.shape[0]
        q = self.q_proj(x).view(T, self.n_heads, self.head_dim)
        k = self.k_proj(x).view(T, self.n_kv, self.head_dim)
        v = self.v_proj(x).view(T, self.n_kv, self.head_dim)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        o = ctx.attend(self.layer_idx, q, k, v)  # [T, n_heads, head_dim]
        return self.o_proj(o.reshape(T, self.n_heads * self.head_dim))


class MLP(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DecoderLayer(nn.Module):
    def __init__(self, cfg: ModelConfig, layer_idx: int):
        super().__init__()
        self.self_attn = Attention(cfg, layer_idx)
        self.mlp = MLP(cfg)
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)

    def forward(self, h, cos, sin, ctx):
        h = h + self.self_attn(self.input_layernorm(h), cos, sin, ctx)
        h = h + self.mlp(self.post_attention_layernorm(h))
        return h


class Backbone(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList(DecoderLayer(cfg, i) for i in range(cfg.num_hidden_layers))
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)


class CausalLM(nn.Module):
    """Parameter names match HF checkpoints, so safetensors load directly."""

    def __init__(self, cfg: ModelConfig, max_pos: int | None = None):
        super().__init__()
        self.cfg = cfg
        self.model = Backbone(cfg)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        self.rotary = RotaryTable(cfg.head_dim, cfg.rope_theta, max_pos or cfg.max_position_embeddings)

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor, ctx) -> torch.Tensor:
        """input_ids, positions: flat [T]. Returns final hidden states [T, hidden]."""
        h = self.model.embed_tokens(input_ids)
        cos, sin = self.rotary(positions)
        for layer in self.model.layers:
            h = layer(h, cos, sin, ctx)
        return self.model.norm(h)

    def compute_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.lm_head(hidden).float()

    @classmethod
    def from_pretrained(cls, model_dir: str, device="cuda", dtype=torch.float16, max_pos: int | None = None):
        from safetensors.torch import load_file

        cfg = ModelConfig.from_pretrained(model_dir)
        with torch.device("meta"):
            model = cls(cfg, max_pos=max_pos)
        model = model.to(dtype).to_empty(device=device)  # allocate once, directly in the target dtype
        state = {}
        for name in sorted(os.listdir(model_dir)):
            if name.endswith(".safetensors"):
                state.update(load_file(os.path.join(model_dir, name), device=str(device)))
        if cfg.tie_word_embeddings or "lm_head.weight" not in state:
            state["lm_head.weight"] = state["model.embed_tokens.weight"]
        missing, unexpected = model.load_state_dict(state, strict=False)
        del state
        missing = [m for m in missing if not m.endswith("inv_freq")]
        if missing or unexpected:
            raise RuntimeError(f"weight mismatch: missing={missing} unexpected={unexpected}")
        model = model.to(dtype)
        # inv_freq must stay fp32 and be computed like HF (on CPU)
        model.rotary.inv_freq = (1.0 / (cfg.rope_theta ** (
            torch.arange(0, cfg.head_dim, 2, dtype=torch.int64).float() / cfg.head_dim))).to(device)
        if cfg.tie_word_embeddings:
            model.lm_head.weight = model.model.embed_tokens.weight
        model.rotary.build(device, dtype)
        model.eval()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()  # hand the checkpoint staging memory back
        return model
