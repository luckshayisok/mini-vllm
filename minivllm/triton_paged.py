"""Phase 8: a Triton paged-attention decode kernel.

The PyTorch decode path copies every sequence's blocks into a padded
[B, max_len, ...] tensor before attention. This kernel instead walks each
sequence's block table and reads K/V straight from the pool, with an online
(flash-style) softmax. One program handles one (sequence, kv_head) pair and all
the query heads that share it (GQA), so each K/V block is loaded once.
"""
from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    HAVE_TRITON = True
except Exception:  # pragma: no cover - triton is optional
    HAVE_TRITON = False


if HAVE_TRITON:

    @triton.jit
    def _paged_decode_kernel(
        Q, K, V, BT, CL, O, scale,
        stride_qb, stride_qh,
        stride_kb, stride_kt, stride_kh,
        stride_btb,
        stride_ob, stride_oh,
        N_REP: tl.constexpr, N_REP_PAD: tl.constexpr,
        BLOCK: tl.constexpr, D: tl.constexpr,
    ):
        b = tl.program_id(0)
        kvh = tl.program_id(1)
        offs_r = tl.arange(0, N_REP_PAD)
        offs_d = tl.arange(0, D)
        offs_t = tl.arange(0, BLOCK)
        rmask = offs_r < N_REP
        heads = kvh * N_REP + offs_r

        q = tl.load(Q + b * stride_qb + heads[:, None] * stride_qh + offs_d[None, :],
                    mask=rmask[:, None], other=0.0).to(tl.float32)
        q = q * scale
        ctx = tl.load(CL + b)

        m_i = tl.full([N_REP_PAD], float("-inf"), tl.float32)
        l_i = tl.zeros([N_REP_PAD], tl.float32)
        acc = tl.zeros([N_REP_PAD, D], tl.float32)

        n_blocks = tl.cdiv(ctx, BLOCK)
        for i in range(0, n_blocks):
            blk = tl.load(BT + b * stride_btb + i).to(tl.int64)
            tok = i * BLOCK + offs_t
            tmask = tok < ctx
            kv_off = blk * stride_kb + offs_t[:, None] * stride_kt + kvh * stride_kh + offs_d[None, :]
            k = tl.load(K + kv_off, mask=tmask[:, None], other=0.0).to(tl.float32)  # [BLOCK, D]
            v = tl.load(V + kv_off, mask=tmask[:, None], other=0.0).to(tl.float32)
            s = tl.sum(q[:, None, :] * k[None, :, :], axis=2)  # [R, BLOCK]
            s = tl.where(tmask[None, :], s, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s, axis=1))
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(s - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.sum(p[:, :, None] * v[None, :, :], axis=1)
            m_i = m_new

        out = acc / l_i[:, None]
        tl.store(O + b * stride_ob + heads[:, None] * stride_oh + offs_d[None, :],
                 out.to(O.dtype.element_ty), mask=rmask[:, None])


def paged_decode_attention(q, k_pool, v_pool, block_tables, context_lens):
    """q: [B, H, d]; k_pool/v_pool: [num_blocks, block_size, kvh, d] -> [B, H, d]."""
    if not HAVE_TRITON:
        raise RuntimeError("triton is not installed")
    B, H, D = q.shape
    _, block_size, KVH, _ = k_pool.shape
    n_rep = H // KVH
    q = q.contiguous()
    out = torch.empty_like(q)
    grid = (B, KVH)
    _paged_decode_kernel[grid](
        q, k_pool, v_pool, block_tables, context_lens, out, D ** -0.5,
        q.stride(0), q.stride(1),
        k_pool.stride(0), k_pool.stride(1), k_pool.stride(2),
        block_tables.stride(0),
        out.stride(0), out.stride(1),
        N_REP=n_rep, N_REP_PAD=triton.next_power_of_2(n_rep),
        BLOCK=block_size, D=D,
    )
    return out


def triton_works(device="cuda") -> bool:
    """Compile and check the kernel once; False if Triton is unusable here."""
    if not HAVE_TRITON or not torch.cuda.is_available():
        return False
    try:
        torch.manual_seed(0)
        B, H, KVH, D, bs, nb = 3, 14, 2, 64, 16, 8
        q = torch.randn(B, H, D, device=device, dtype=torch.float16)
        kp = torch.randn(nb, bs, KVH, D, device=device, dtype=torch.float16)
        vp = torch.randn(nb, bs, KVH, D, device=device, dtype=torch.float16)
        bt = torch.tensor([[0, 1, 2], [3, 4, 0], [5, 6, 7]], device=device, dtype=torch.int32)
        cl = torch.tensor([40, 17, 48], device=device, dtype=torch.int32)
        out = paged_decode_attention(q, kp, vp, bt, cl)
        # reference
        ref = []
        for i in range(B):
            n = int(cl[i])
            K = kp[bt[i].long()].reshape(-1, KVH, D)[:n].float().repeat_interleave(H // KVH, 1)
            V = vp[bt[i].long()].reshape(-1, KVH, D)[:n].float().repeat_interleave(H // KVH, 1)
            s = torch.einsum("hd,thd->ht", q[i].float(), K) * D ** -0.5
            ref.append(torch.einsum("ht,thd->hd", s.softmax(-1), V))
        ref = torch.stack(ref)
        return torch.allclose(out.float(), ref, atol=2e-2, rtol=2e-2)
    except Exception as e:  # pragma: no cover
        print(f"[triton] disabled: {type(e).__name__}: {str(e)[:200]}")
        return False
