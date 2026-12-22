"""Offline generation loops for Phases 1-3 (greedy, for correctness and baselines)."""
from __future__ import annotations

import torch

from .attention import ContiguousKVContext, NoCacheContext


@torch.inference_mode()
def generate_naive(model, prompt_ids: list[int], max_new_tokens: int, eos_ids=(), on_token=None) -> list[int]:
    """Phase 1: run the WHOLE sequence through the model for every new token. O(n^2)."""
    dev = model.lm_head.weight.device
    ids = list(prompt_ids)
    out = []
    for _ in range(max_new_tokens):
        x = torch.tensor(ids, device=dev)
        pos = torch.arange(len(ids), device=dev)
        h = model(x, pos, NoCacheContext(1, len(ids)))
        tok = int(model.compute_logits(h[-1:]).argmax(-1))
        out.append(tok)
        ids.append(tok)
        if on_token:
            on_token(tok)
        if tok in eos_ids:
            break
    return out


@torch.inference_mode()
def generate_kv(model, prompt_ids: list[int], max_new_tokens: int, eos_ids=()) -> list[int]:
    """Phase 2: prefill the prompt once, then decode one token at a time from the cache."""
    return generate_static_batch(model, [prompt_ids], max_new_tokens, eos_ids)[0][0]


@torch.inference_mode()
def generate_static_batch(model, prompts: list[list[int]], max_new_tokens: int, eos_ids=(),
                          pad_id: int = 0, stop_at_eos: bool = True):
    """Phase 3: static batching with left padding and a contiguous cache.

    Every row reserves prompt_max + max_new_tokens cache slots, and the batch
    runs until its slowest row is done -- the two problems Phases 4/5 fix.
    Returns (outputs, stats).
    """
    cfg = model.cfg
    dev = model.lm_head.weight.device
    dtype = model.lm_head.weight.dtype
    B = len(prompts)
    L = max(len(p) for p in prompts)
    max_len = L + max_new_tokens
    ctx = ContiguousKVContext(cfg.num_hidden_layers, B, cfg.num_key_value_heads, cfg.head_dim, max_len, dtype, dev)

    ids = torch.full((B, L), pad_id, dtype=torch.long, device=dev)
    attn = torch.zeros((B, max_len), dtype=torch.bool, device=dev)
    for i, p in enumerate(prompts):
        ids[i, L - len(p):] = torch.tensor(p, device=dev)
        attn[i, L - len(p):L] = True

    # positions follow HF: cumulative count of real tokens, pads get position 0... clipped
    pos = (attn[:, :L].long().cumsum(-1) - 1).clamp(min=0)
    causal = torch.tril(torch.ones(L, L, dtype=torch.bool, device=dev))
    mask = (causal[None] & attn[:, None, :L])[:, None]  # [B,1,L,L]
    # rows that are all padding would produce NaN; let pads attend to themselves
    eye = torch.eye(L, dtype=torch.bool, device=dev)[None, None]
    mask = mask | (eye & ~attn[:, None, None, :L])
    padded = any(len(p) != L for p in prompts)
    ctx.set_step(0, L, mask if padded else None)
    h = model(ids.reshape(-1), pos.reshape(-1), ctx).view(B, L, -1)
    next_tok = model.compute_logits(h[:, -1]).argmax(-1)

    outs = [[] for _ in range(B)]
    done = torch.zeros(B, dtype=torch.bool, device=dev)
    eos = torch.tensor(list(eos_ids) or [-1], device=dev)
    cur_pos = pos[:, -1] + 1
    steps = 0
    for t in range(max_new_tokens):
        toks = next_tok.tolist()
        dn = done.tolist()
        for i in range(B):
            if not dn[i]:
                outs[i].append(toks[i])
        if stop_at_eos:
            done |= torch.isin(next_tok, eos)
            if bool(done.all()):
                break
        if t == max_new_tokens - 1:
            break
        attn[:, L + t] = True
        m = attn[:, None, None, :L + t + 1]
        ctx.set_step(L + t, 1, m if padded else None)
        h = model(next_tok, cur_pos, ctx)
        next_tok = model.compute_logits(h).argmax(-1)
        cur_pos = cur_pos + 1
        steps += 1
    stats = {
        "reserved_tokens": B * max_len,
        "used_tokens": sum(len(p) + len(o) for p, o in zip(prompts, outs)),
        "decode_steps": steps + 1,
    }
    return outs, stats
