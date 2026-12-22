"""Attention contexts: each one decides where K/V live and how attention reads them.

    NoCacheContext      Phase 1  recompute everything every step
    ContiguousKVContext Phase 2/3 one [B, kv_heads, max_len, d] buffer per layer
    PagedPrefillContext Phase 4/5 write prompt K/V into blocks, attend within the prompt
    PagedDecodeContext  Phase 4/5 read K/V for every sequence through its block table
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from . import triton_paged


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """[B, kv_heads, S, d] -> [B, kv_heads * n_rep, S, d] (same as HF's repeat_kv)."""
    if n_rep == 1:
        return x
    b, h, s, d = x.shape
    return x[:, :, None, :, :].expand(b, h, n_rep, s, d).reshape(b, h * n_rep, s, d)


def _sdpa(q, k, v, mask=None, is_causal=False):
    """q: [B, H, Sq, d]; k, v: [B, KVH, Sk, d]."""
    n_rep = q.shape[1] // k.shape[1]
    k, v = repeat_kv(k, n_rep), repeat_kv(v, n_rep)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=is_causal)


class NoCacheContext:
    """Full causal attention over B equal-length (possibly left-padded) rows."""

    def __init__(self, batch: int, seqlen: int, mask: torch.Tensor | None = None):
        self.B, self.S, self.mask = batch, seqlen, mask

    def attend(self, layer, q, k, v):
        B, S = self.B, self.S
        q = q.view(B, S, *q.shape[1:]).transpose(1, 2)
        k = k.view(B, S, *k.shape[1:]).transpose(1, 2)
        v = v.view(B, S, *v.shape[1:]).transpose(1, 2)
        o = _sdpa(q, k, v, mask=self.mask, is_causal=self.mask is None and S > 1)
        return o.transpose(1, 2).reshape(B * S, q.shape[1], q.shape[-1])


class ContiguousKVContext:
    """The classic HF-style cache: every request reserves max_len slots up front.

    That up-front reservation is exactly the waste PagedAttention removes.
    """

    def __init__(self, num_layers, batch, n_kv, head_dim, max_len, dtype, device):
        shape = (num_layers, batch, n_kv, max_len, head_dim)
        self.k = torch.empty(shape, dtype=dtype, device=device)
        self.v = torch.empty(shape, dtype=dtype, device=device)
        self.B, self.max_len = batch, max_len
        self.start, self.S, self.mask = 0, 0, None

    def reserved_bytes(self) -> int:
        return self.k.numel() * self.k.element_size() * 2

    def set_step(self, start: int, seqlen: int, mask: torch.Tensor | None):
        """Next forward writes positions [start, start+seqlen). mask: [B,1,S,start+S] bool or None."""
        assert start + seqlen <= self.max_len, "contiguous cache overflow"
        self.start, self.S, self.mask = start, seqlen, mask

    def attend(self, layer, q, k, v):
        B, S, s0 = self.B, self.S, self.start
        q = q.view(B, S, *q.shape[1:]).transpose(1, 2)
        self.k[layer, :, :, s0:s0 + S] = k.view(B, S, *k.shape[1:]).transpose(1, 2)
        self.v[layer, :, :, s0:s0 + S] = v.view(B, S, *v.shape[1:]).transpose(1, 2)
        K = self.k[layer, :, :, :s0 + S]
        V = self.v[layer, :, :, :s0 + S]
        causal = self.mask is None and s0 == 0 and S > 1
        o = _sdpa(q, K, V, mask=self.mask, is_causal=causal)
        return o.transpose(1, 2).reshape(B * S, q.shape[1], q.shape[-1])


class KVPool:
    """One big preallocated KV tensor per layer, carved into fixed-size blocks.

    Layout per layer: [num_blocks, block_size, kv_heads, head_dim].
    A token's physical slot is block_id * block_size + offset.
    """

    def __init__(self, num_layers, num_blocks, block_size, n_kv, head_dim, dtype, device):
        shape = (num_layers, num_blocks, block_size, n_kv, head_dim)
        self.k = torch.empty(shape, dtype=dtype, device=device)
        self.v = torch.empty(shape, dtype=dtype, device=device)
        self.num_blocks, self.block_size = num_blocks, block_size

    def write(self, layer, slots, k, v):
        kf = self.k[layer].view(-1, *k.shape[1:])
        vf = self.v[layer].view(-1, *v.shape[1:])
        kf.index_copy_(0, slots, k)
        vf.index_copy_(0, slots, v)

    def bytes(self) -> int:
        return self.k.numel() * self.k.element_size() * 2


class PagedPrefillContext:
    """Prefill several prompts packed back-to-back in one flat token batch.

    No padding: attention uses a block-diagonal causal mask so prompts never see
    each other. K/V are written into each prompt's own blocks as a side effect.
    """

    def __init__(self, pool: KVPool, slots: torch.Tensor, seq_lens: list[int], device):
        self.pool, self.slots = pool, slots
        self.single = len(seq_lens) == 1
        self.mask = None
        if not self.single:
            seq_id = torch.repeat_interleave(
                torch.arange(len(seq_lens), device=device), torch.tensor(seq_lens, device=device))
            pos = torch.cat([torch.arange(n, device=device) for n in seq_lens])
            same = seq_id[:, None] == seq_id[None, :]
            causal = pos[None, :] <= pos[:, None]
            self.mask = (same & causal)[None, None]  # [1,1,T,T]

    def attend(self, layer, q, k, v):
        self.pool.write(layer, self.slots, k, v)
        qb, kb, vb = (t.transpose(0, 1)[None] for t in (q, k, v))  # [1, H, T, d]
        o = _sdpa(qb, kb, vb, mask=self.mask, is_causal=self.single and q.shape[0] > 1)
        return o[0].transpose(0, 1)


class PagedDecodeContext:
    """One new token per running sequence; K/V history is read via block tables."""

    def __init__(self, pool: KVPool, slots, block_tables, context_lens, use_triton: bool):
        self.pool, self.slots = pool, slots
        self.block_tables = block_tables  # [B, max_blocks] int32
        self.context_lens = context_lens  # [B] int32 (includes the new token)
        self.use_triton = use_triton
        self.max_len = int(block_tables.shape[1]) * pool.block_size
        if not use_triton:
            ar = torch.arange(self.max_len, device=context_lens.device)
            self.mask = (ar[None, :] < context_lens[:, None])[:, None, None, :]  # [B,1,1,L]

    def attend(self, layer, q, k, v):
        self.pool.write(layer, self.slots, k, v)
        if self.use_triton:
            return triton_paged.paged_decode_attention(
                q, self.pool.k[layer], self.pool.v[layer], self.block_tables, self.context_lens)
        # PyTorch reference path: gather every block of every sequence, pad, mask.
        B = q.shape[0]
        Kc = self.pool.k[layer][self.block_tables]  # [B, nb, bs, kvh, d]
        Vc = self.pool.v[layer][self.block_tables]
        Kc = Kc.reshape(B, self.max_len, *Kc.shape[3:]).transpose(1, 2)
        Vc = Vc.reshape(B, self.max_len, *Vc.shape[3:]).transpose(1, 2)
        o = _sdpa(q[:, :, None, :], Kc, Vc, mask=self.mask)  # q [B,H,1,d]
        return o[:, :, 0, :]
