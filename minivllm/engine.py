"""The engine: scheduler -> model runner -> sampler, one iteration per step()."""
from __future__ import annotations

import time
from dataclasses import dataclass

import torch

from .attention import KVPool, PagedDecodeContext, PagedPrefillContext
from .model import CausalLM
from .scheduler import SamplingParams, Scheduler, Sequence


# ---------------------------------------------------------------- sampler ---
def sample(logits: torch.Tensor, seqs: list[Sequence]) -> list[int]:
    """logits: [B, V] fp32. Greedy rows use argmax; others temperature/top-k/top-p."""
    greedy = logits.argmax(-1)
    temps = [s.params.temperature for s in seqs]
    if all(t <= 0 for t in temps):
        return greedy.tolist()
    dev = logits.device
    t = torch.tensor([max(x, 1e-5) for x in temps], device=dev)
    logits = logits / t[:, None]
    top_ks = [s.params.top_k for s in seqs]
    if any(k > 0 for k in top_ks):
        kmax = max(k for k in top_ks if k > 0)
        vals = logits.topk(kmax, dim=-1).values
        k_idx = torch.tensor([(k if k > 0 else kmax) - 1 for k in top_ks], device=dev)
        kth = vals.gather(1, k_idx[:, None])
        no_k = torch.tensor([k <= 0 for k in top_ks], device=dev)[:, None]
        logits = torch.where((logits < kth) & ~no_k, float("-inf"), logits)
    top_ps = [s.params.top_p for s in seqs]
    if any(p < 1.0 for p in top_ps):
        p = torch.tensor(top_ps, device=dev)[:, None]
        sorted_logits, order = logits.sort(dim=-1, descending=True)
        probs = sorted_logits.softmax(-1)
        cum = probs.cumsum(-1)
        drop = (cum - probs) > p  # keep the smallest prefix whose mass reaches p
        sorted_logits = sorted_logits.masked_fill(drop, float("-inf"))
        logits = torch.full_like(logits, float("-inf")).scatter(1, order, sorted_logits)
    sampled = torch.multinomial(logits.softmax(-1), 1)[:, 0]
    is_greedy = torch.tensor([x <= 0 for x in temps], device=dev)
    return torch.where(is_greedy, greedy, sampled).tolist()


# ----------------------------------------------------------- model runner ---
class ModelRunner:
    """Turns scheduled sequences into flat tensors + an attention context.

    Decode steps can replay CUDA graphs: on a small model the GPU finishes each
    kernel faster than Python can launch the next one, so a decode step is
    bound by ~1,200 kernel launches. A graph captured per batch size replays
    the whole step (all 24 layers + lm_head) as one launch.
    """

    GRAPH_SIZES = [1, 2, 4, 8, 12, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256]

    def __init__(self, model: CausalLM, pool: KVPool, use_triton: bool, dummy_block: int,
                 max_num_seqs: int, max_model_len: int, use_cuda_graph: bool):
        self.model, self.pool = model, pool
        self.bs = pool.block_size
        self.dev = model.lm_head.weight.device
        self.use_triton = use_triton
        self.dummy_block = dummy_block  # padded graph rows write here, never read
        self.graphs: dict[int, tuple] = {}
        if use_cuda_graph and use_triton:  # graphs need static shapes -> the Triton kernel
            self._capture(max_num_seqs, max_model_len)

    def _slot(self, seq: Sequence, pos: int) -> int:
        return seq.block_table[pos // self.bs] * self.bs + pos % self.bs

    @torch.inference_mode()
    def prefill(self, seqs: list[Sequence]) -> torch.Tensor:
        ids, pos, slots, lens = [], [], [], []
        for s in seqs:
            toks = s.all_ids
            n = len(toks)
            ids += toks
            pos += range(n)
            bt, bs = s.block_table, self.bs
            slots += [bt[p // bs] * bs + p % bs for p in range(n)]
            lens.append(n)
        dev = self.dev
        ctx = PagedPrefillContext(self.pool, torch.tensor(slots, device=dev), lens, dev)
        h = self.model(torch.tensor(ids, device=dev), torch.tensor(pos, device=dev), ctx)
        last = torch.tensor(lens, device=dev).cumsum(0) - 1
        return self.model.compute_logits(h[last])

    # -------------------------------------------------------------- cuda graphs
    @torch.inference_mode()
    def _capture(self, max_num_seqs: int, max_model_len: int):
        sizes = [b for b in self.GRAPH_SIZES if b <= max_num_seqs]
        if not sizes or sizes[-1] < max_num_seqs:
            sizes.append(max_num_seqs)
        maxB = sizes[-1]
        self.max_blocks = -(-max_model_len // self.bs)
        dev = self.dev
        self.g_ids = torch.zeros(maxB, dtype=torch.long, device=dev)
        self.g_pos = torch.zeros(maxB, dtype=torch.long, device=dev)
        self.g_slots = torch.full((maxB,), self.dummy_block * self.bs, dtype=torch.long, device=dev)
        self.g_bt = torch.full((maxB, self.max_blocks), self.dummy_block, dtype=torch.int32, device=dev)
        self.g_cl = torch.ones(maxB, dtype=torch.int32, device=dev)
        pool = None
        for B in reversed(sizes):  # biggest first so smaller graphs reuse its memory pool
            ctx = PagedDecodeContext(self.pool, self.g_slots[:B], self.g_bt[:B], self.g_cl[:B], True)
            for _ in range(2):  # warm up (Triton compile, cuBLAS heuristics)
                self.model.compute_logits(self.model(self.g_ids[:B], self.g_pos[:B], ctx))
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=pool):
                out = self.model.compute_logits(self.model(self.g_ids[:B], self.g_pos[:B], ctx))
            pool = g.pool()
            self.graphs[B] = (g, out)
        torch.cuda.synchronize()
        self.graph_sizes = sorted(self.graphs)

    @torch.inference_mode()
    def decode(self, seqs: list[Sequence]) -> torch.Tensor:
        dev = self.dev
        B = len(seqs)
        ids = [s.output_ids[-1] if s.output_ids else s.prompt_ids[-1] for s in seqs]
        pos = [s.num_tokens - 1 for s in seqs]
        slots = [self._slot(s, p) for s, p in zip(seqs, pos)]
        nb = max(len(s.block_table) for s in seqs)
        bt = [s.block_table + [self.dummy_block] * (nb - len(s.block_table)) for s in seqs]
        cl = [p + 1 for p in pos]

        if self.graphs and B <= self.graph_sizes[-1]:
            Bg = next(b for b in self.graph_sizes if b >= B)
            self.g_ids[:B].copy_(torch.tensor(ids), non_blocking=True)
            self.g_pos[:B].copy_(torch.tensor(pos), non_blocking=True)
            self.g_slots[:B].copy_(torch.tensor(slots), non_blocking=True)
            self.g_bt[:B, :nb].copy_(torch.tensor(bt, dtype=torch.int32), non_blocking=True)
            self.g_cl[:B].copy_(torch.tensor(cl, dtype=torch.int32), non_blocking=True)
            if Bg > B:  # padding rows: write to the dummy block, attend to 1 token
                self.g_slots[B:Bg].fill_(self.dummy_block * self.bs)
                self.g_bt[B:Bg, 0].fill_(self.dummy_block)
                self.g_cl[B:Bg].fill_(1)
            g, out = self.graphs[Bg]
            g.replay()
            return out[:B]

        ctx = PagedDecodeContext(
            self.pool,
            torch.tensor(slots, device=dev),
            torch.tensor(bt, device=dev, dtype=torch.int32),
            torch.tensor(cl, device=dev, dtype=torch.int32),
            self.use_triton,
        )
        h = self.model(torch.tensor(ids, device=dev), torch.tensor(pos, device=dev), ctx)
        return self.model.compute_logits(h)

# ----------------------------------------------------------------- engine ---
@dataclass
class StepOutput:
    seq: Sequence
    token: int
    finished: bool


@dataclass
class EngineConfig:
    model_dir: str
    dtype: str = "float16"
    block_size: int = 16
    gpu_memory_utilization: float = 0.85  # fraction of *total* GPU memory we may use
    num_blocks: int | None = None          # override automatic sizing
    max_num_seqs: int = 128
    max_num_batched_tokens: int = 2048
    max_model_len: int = 4096
    use_triton: bool | None = None         # None = auto-detect
    use_cuda_graph: bool = True            # replay decode steps as CUDA graphs (needs triton)


class LLMEngine:
    def __init__(self, cfg: EngineConfig, model: CausalLM | None = None, device="cuda"):
        self.cfg = cfg
        dtype = getattr(torch, cfg.dtype)
        self.model = model or CausalLM.from_pretrained(cfg.model_dir, device=device, dtype=dtype,
                                                       max_pos=cfg.max_model_len)
        mc = self.model.cfg
        per_block = mc.kv_bytes_per_token(dtype) * cfg.block_size
        if cfg.num_blocks is None:
            torch.cuda.synchronize()
            free, total = torch.cuda.mem_get_info()
            used = total - free
            # leave headroom for activations (prefill of max_num_batched_tokens)
            # prefill activations + logits + CUDA-graph memory pool + allocator slack
            act = (cfg.max_num_batched_tokens * mc.intermediate_size * 6 * 2
                   + cfg.max_num_seqs * mc.vocab_size * 6 + (384 << 20))
            budget = int(total * cfg.gpu_memory_utilization) - used - act
            num_blocks = max(budget // per_block, 64)
        else:
            num_blocks = cfg.num_blocks
        # one extra physical block that the allocator never hands out: a scratch
        # target for padded rows in CUDA-graph decode
        self.pool = KVPool(mc.num_hidden_layers, num_blocks + 1, cfg.block_size,
                           mc.num_key_value_heads, mc.head_dim, dtype, device)
        if cfg.use_triton is None:
            from .triton_paged import triton_works
            cfg.use_triton = triton_works(device)
        self.runner = ModelRunner(self.model, self.pool, cfg.use_triton, dummy_block=num_blocks,
                                  max_num_seqs=cfg.max_num_seqs, max_model_len=cfg.max_model_len,
                                  use_cuda_graph=cfg.use_cuda_graph)
        self.scheduler = Scheduler(num_blocks, cfg.block_size, cfg.max_num_seqs, cfg.max_num_batched_tokens)
        self.eos_ids: set[int] = set()
        self.stats = {"prefill_tokens": 0, "decode_tokens": 0, "steps": 0}

    @property
    def num_blocks(self) -> int:
        return self.scheduler.alloc.num_blocks

    def add_request(self, prompt_ids: list[int], params: SamplingParams) -> Sequence:
        if len(prompt_ids) + 1 > self.cfg.max_model_len:
            raise ValueError(f"prompt has {len(prompt_ids)} tokens; max_model_len is {self.cfg.max_model_len}")
        seq = Sequence(list(prompt_ids), params)
        self.scheduler.add(seq)
        return seq

    def abort(self, seq_id: int):
        self.scheduler.abort(seq_id)

    def has_work(self) -> bool:
        return self.scheduler.has_work()

    def _check_stop(self, seq: Sequence, tok: int) -> str | None:
        p = seq.params
        if not p.ignore_eos and (tok in self.eos_ids or tok in p.stop_token_ids):
            return "stop"
        if len(seq.output_ids) >= p.max_tokens or seq.num_tokens >= self.cfg.max_model_len:
            return "length"
        return None

    def step(self) -> list[StepOutput]:
        sched = self.scheduler.schedule()
        if sched.kind == "idle":
            return []
        if sched.kind == "prefill":
            logits = self.runner.prefill(sched.seqs)
            self.stats["prefill_tokens"] += sum(s.num_tokens for s in sched.seqs)
        else:
            logits = self.runner.decode(sched.seqs)
            self.stats["decode_tokens"] += len(sched.seqs)
        self.stats["steps"] += 1
        toks = sample(logits, sched.seqs)
        now = time.perf_counter()
        outs = []
        for seq, tok in zip(sched.seqs, toks):
            seq.output_ids.append(tok)
            if seq.first_token_time is None:
                seq.first_token_time = now
            reason = self._check_stop(seq, tok)
            if reason:
                self.scheduler.finish(seq, reason)
            outs.append(StepOutput(seq, tok, reason is not None))
        return outs

    def generate(self, prompts: list[list[int]], params: SamplingParams | list[SamplingParams]):
        """Offline convenience: run everything to completion, return output ids in order."""
        if isinstance(params, SamplingParams):
            params = [params] * len(prompts)
        seqs = [self.add_request(p, sp) for p, sp in zip(prompts, params)]
        while self.has_work():
            self.step()
        return [s.output_ids for s in seqs], seqs
