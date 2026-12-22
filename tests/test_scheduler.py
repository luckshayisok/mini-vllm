"""CPU-only tests for the block allocator and continuous-batching scheduler.

A fake "model" decides each next token deterministically from the sequence so
far, so we can check that preemption + recompute never changes the output.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from minivllm.scheduler import BlockAllocator, SamplingParams, Scheduler, Sequence, Status, blocks_needed


def fake_next(ids):
    return (sum(ids) * 31 + len(ids)) % 1000


def run(sched: Scheduler, seqs, max_steps=10_000, check=None):
    for s in seqs:
        sched.add(s)
    kinds = []
    for _ in range(max_steps):
        if not sched.has_work():
            break
        out = sched.schedule()
        kinds.append((out.kind, len(out.seqs)))
        if check:
            check(sched, out)
        for s in out.seqs:
            # invariant: every token whose KV will be written has a slot
            assert len(s.block_table) * sched.block_size >= s.num_tokens
            s.output_ids.append(fake_next(s.all_ids))
            if len(s.output_ids) >= s.params.max_tokens:
                sched.finish(s, "length")
    return kinds


def test_allocator_free_list():
    a = BlockAllocator(4)
    x = a.allocate(3)
    assert a.num_free == 1 and len(set(x)) == 3
    with pytest.raises(MemoryError):
        a.allocate(2)
    a.free(x)
    assert a.num_free == 4


def test_blocks_needed():
    assert blocks_needed(1, 16) == 1
    assert blocks_needed(16, 16) == 1
    assert blocks_needed(17, 16) == 2


def test_all_finish_and_blocks_return():
    sched = Scheduler(num_blocks=64, block_size=4, max_num_seqs=8)
    seqs = [Sequence(list(range(1, 3 + i)), SamplingParams(max_tokens=5 + 3 * i)) for i in range(10)]
    run(sched, seqs)
    assert all(s.status == Status.FINISHED for s in seqs)
    assert sched.alloc.num_free == 64
    for s in seqs:
        assert len(s.output_ids) == s.params.max_tokens


def test_continuous_admission_no_head_of_line_blocking():
    """A short request that arrives with a long one finishes long before it."""
    sched = Scheduler(num_blocks=256, block_size=4, max_num_seqs=4)
    long = Sequence([1, 2, 3], SamplingParams(max_tokens=200))
    shorts = [Sequence([4, 5], SamplingParams(max_tokens=3)) for _ in range(6)]
    run(sched, [long] + shorts)
    # 6 shorts (more than max_num_seqs) all ran to completion while long was still decoding
    assert all(s.finish_time < long.finish_time for s in shorts)


def test_preemption_recompute_gives_identical_output():
    prompts = [list(range(1, 6 + i)) for i in range(6)]

    def outputs(num_blocks):
        sched = Scheduler(num_blocks=num_blocks, block_size=4, max_num_seqs=16)
        seqs = [Sequence(list(p), SamplingParams(max_tokens=30)) for p in prompts]
        run(sched, seqs)
        return [s.output_ids for s in seqs], sched.num_preemptions

    big, p0 = outputs(1000)
    small, p1 = outputs(12)  # far too small for 6 concurrent sequences
    assert p0 == 0 and p1 > 0
    assert big == small


def test_abort_frees_blocks():
    sched = Scheduler(num_blocks=16, block_size=4)
    s = Sequence([1, 2, 3, 4, 5], SamplingParams(max_tokens=10))
    sched.add(s)
    sched.schedule()
    assert sched.alloc.num_free < 16
    sched.abort(s.seq_id)
    assert sched.alloc.num_free == 16 and not sched.has_work()


def test_paged_waste_under_one_block():
    sched = Scheduler(num_blocks=500, block_size=16, max_num_seqs=64)
    seqs = [Sequence(list(range(1, 2 + 7 * i)), SamplingParams(max_tokens=100)) for i in range(20)]
    for s in seqs:
        sched.add(s)
    for _ in range(40):
        out = sched.schedule()
        for s in out.seqs:
            s.output_ids.append(1)
        for s in sched.running:
            assert len(s.block_table) - blocks_needed(s.num_tokens, 16) <= 1
