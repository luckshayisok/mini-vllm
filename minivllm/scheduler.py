"""Phase 4/5: block allocator + iteration-level (continuous batching) scheduler.

Analogy from the PagedAttention paper: blocks are pages, tokens are bytes,
sequences are processes, and each sequence's block table is its page table.
"""
from __future__ import annotations

import itertools
import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum


@dataclass
class SamplingParams:
    max_tokens: int = 256
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = -1
    ignore_eos: bool = False
    stop_token_ids: tuple[int, ...] = ()


class Status(Enum):
    WAITING = 0
    RUNNING = 1
    FINISHED = 2


_ids = itertools.count()


@dataclass(eq=False)
class Sequence:
    prompt_ids: list[int]
    params: SamplingParams
    seq_id: int = field(default_factory=lambda: next(_ids))
    output_ids: list[int] = field(default_factory=list)
    block_table: list[int] = field(default_factory=list)
    status: Status = Status.WAITING
    finish_reason: str | None = None
    arrival: float = field(default_factory=time.perf_counter)
    first_token_time: float | None = None
    finish_time: float | None = None
    num_preemptions: int = 0

    @property
    def num_tokens(self) -> int:
        return len(self.prompt_ids) + len(self.output_ids)

    @property
    def all_ids(self) -> list[int]:
        return self.prompt_ids + self.output_ids


class BlockAllocator:
    """Free-list allocator over physical KV blocks."""

    def __init__(self, num_blocks: int):
        self.num_blocks = num_blocks
        self.free_list: deque[int] = deque(range(num_blocks))

    @property
    def num_free(self) -> int:
        return len(self.free_list)

    def allocate(self, n: int) -> list[int]:
        if n > len(self.free_list):
            raise MemoryError(f"need {n} blocks, {len(self.free_list)} free")
        return [self.free_list.popleft() for _ in range(n)]

    def free(self, blocks: list[int]):
        self.free_list.extend(blocks)


def blocks_needed(num_tokens: int, block_size: int) -> int:
    return (num_tokens + block_size - 1) // block_size


@dataclass
class SchedulerOutput:
    kind: str  # "prefill" | "decode" | "idle"
    seqs: list[Sequence]
    preempted: list[Sequence] = field(default_factory=list)


class Scheduler:
    """Waiting queue + running set; the batch is re-decided at every step (Orca)."""

    def __init__(self, num_blocks: int, block_size: int, max_num_seqs: int = 128,
                 max_num_batched_tokens: int = 2048, watermark: float = 0.01):
        self.alloc = BlockAllocator(num_blocks)
        self.block_size = block_size
        self.max_num_seqs = max_num_seqs
        self.max_num_batched_tokens = max_num_batched_tokens
        self.watermark_blocks = max(1, int(watermark * num_blocks))
        self.waiting: deque[Sequence] = deque()
        self.running: list[Sequence] = []
        self.num_preemptions = 0

    # -- queue management ---------------------------------------------------
    def add(self, seq: Sequence):
        if blocks_needed(seq.num_tokens + 1, self.block_size) > self.alloc.num_blocks:
            raise ValueError("sequence can never fit in the KV cache")
        self.waiting.append(seq)

    def has_work(self) -> bool:
        return bool(self.waiting or self.running)

    def finish(self, seq: Sequence, reason: str):
        seq.status = Status.FINISHED
        seq.finish_reason = reason
        seq.finish_time = time.perf_counter()
        self.alloc.free(seq.block_table)
        seq.block_table = []
        if seq in self.running:
            self.running.remove(seq)

    def abort(self, seq_id: int) -> Sequence | None:
        for q in (self.running, self.waiting):
            for s in list(q):
                if s.seq_id == seq_id:
                    if s.status == Status.WAITING:
                        self.waiting.remove(s)
                        s.status = Status.FINISHED
                        s.finish_reason = "abort"
                    else:
                        self.finish(s, "abort")
                    return s
        return None

    def _preempt(self, seq: Sequence):
        """Recompute-style preemption: drop its KV, requeue it at the front.

        Its generated tokens are kept, so when readmitted the prefill covers
        prompt + output and generation resumes exactly where it stopped.
        """
        self.alloc.free(seq.block_table)
        seq.block_table = []
        seq.status = Status.WAITING
        seq.num_preemptions += 1
        self.num_preemptions += 1
        self.waiting.appendleft(seq)

    # -- the per-step decision ------------------------------------------------
    def schedule(self) -> SchedulerOutput:
        # 1) Admit waiting requests (FCFS) while blocks and token budget remain.
        prefill: list[Sequence] = []
        budget = self.max_num_batched_tokens
        while self.waiting and len(self.running) + len(prefill) < self.max_num_seqs:
            seq = self.waiting[0]
            need = blocks_needed(seq.num_tokens, self.block_size)
            # keep a few blocks spare so running sequences can keep growing
            reserve = self.watermark_blocks if self.running else 0
            if need > self.alloc.num_free - reserve:
                break
            if prefill and seq.num_tokens > budget:
                break
            self.waiting.popleft()
            seq.block_table = self.alloc.allocate(need)
            seq.status = Status.RUNNING
            prefill.append(seq)
            budget -= seq.num_tokens
        if prefill:
            self.running.extend(prefill)
            return SchedulerOutput("prefill", prefill)

        if not self.running:
            return SchedulerOutput("idle", [])

        # 2) Decode everyone running; each needs a slot for its newest token.
        preempted = []
        i = 0
        while i < len(self.running):
            seq = self.running[i]
            if len(seq.block_table) * self.block_size < seq.num_tokens:
                if self.alloc.num_free == 0:
                    victim = self.running.pop()  # newest request loses its blocks
                    self._preempt(victim)
                    preempted.append(victim)
                    continue  # retry the same seq (unless it was the victim)
                seq.block_table.extend(self.alloc.allocate(1))
            i += 1
        return SchedulerOutput("decode", list(self.running), preempted)

    # -- stats -------------------------------------------------------------
    def kv_usage(self) -> dict:
        used_blocks = self.alloc.num_blocks - self.alloc.num_free
        used_tokens = sum(s.num_tokens for s in self.running)
        return {
            "blocks_total": self.alloc.num_blocks,
            "blocks_used": used_blocks,
            "tokens_stored": used_tokens,
            "slots_allocated": used_blocks * self.block_size,
            "waste_frac": 0.0 if not used_blocks else 1 - used_tokens / (used_blocks * self.block_size),
        }
