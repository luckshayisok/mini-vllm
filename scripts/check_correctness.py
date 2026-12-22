"""The rule every phase keeps: greedy output must match Hugging Face transformers.

Runs HF first (then frees it, so this fits on a 4 GB GPU), then checks every
generation path we wrote against it, and logs tokens/s for the Phase 1 and 2 loops.

    python scripts/check_correctness.py --dtype float32   # strict, bit-for-bit numerics
    python scripts/check_correctness.py --dtype float16   # what the server runs
"""
import argparse
import gc
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from minivllm.engine import EngineConfig, LLMEngine
from minivllm.generate import generate_kv, generate_naive, generate_static_batch
from minivllm.model import CausalLM
from minivllm.scheduler import SamplingParams
from minivllm.utils import chat_ids

PROMPTS = [
    "Explain why the sky is blue in two sentences.",
    "Write a haiku about GPUs.",
    "What is 17 * 23? Show your work.",
    "List three uses of a hash map.",
    "Translate 'good morning, how are you?' into French and Spanish.",
    "Write a Python function that reverses a linked list.",
]


def compare(name, ref, got):
    """Return (exact matches, mean matching-prefix fraction)."""
    exact, frac = 0, 0.0
    for r, g in zip(ref, got):
        n = 0
        while n < min(len(r), len(g)) and r[n] == g[n]:
            n += 1
        exact += int(r == g)
        frac += n / max(len(r), 1)
    frac /= len(ref)
    print(f"  {name:<28} exact {exact}/{len(ref)}   matching prefix {frac * 100:5.1f}%")
    return exact, frac


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--max-new", type=int, default=48)
    ap.add_argument("--out", default="results/correctness_{dtype}.json")
    args = ap.parse_args()
    dtype = getattr(torch, args.dtype)
    tok = AutoTokenizer.from_pretrained(args.model)
    eos = [tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id]
    prompts = [chat_ids(tok, [{"role": "user", "content": p}]) for p in PROMPTS]

    # --- reference: HF transformers, one prompt at a time, greedy
    hf = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).cuda().eval()
    ref = []
    for p in prompts:
        out = hf.generate(torch.tensor([p]).cuda(), max_new_tokens=args.max_new, do_sample=False,
                          repetition_penalty=1.0, top_k=None, top_p=None, temperature=None,
                          eos_token_id=eos, pad_token_id=tok.eos_token_id)
        ref.append(out[0, len(p):].tolist())
    del hf
    gc.collect()
    torch.cuda.empty_cache()
    print(f"HF reference done ({args.dtype}). Sample: {tok.decode(ref[0], skip_special_tokens=True)[:80]!r}")

    model = CausalLM.from_pretrained(args.model, dtype=dtype, max_pos=4096)
    results = {"dtype": args.dtype, "gpu": torch.cuda.get_device_name(0)}

    # Phase 1: naive loop
    torch.cuda.synchronize(); t = time.perf_counter()
    naive = [generate_naive(model, p, args.max_new, eos) for p in prompts]
    torch.cuda.synchronize(); dt = time.perf_counter() - t
    results["phase1_naive_tok_s"] = sum(map(len, naive)) / dt
    results["phase1"] = compare("phase1 naive (no cache)", ref, naive)

    # Phase 2: KV cache
    torch.cuda.synchronize(); t = time.perf_counter()
    kv = [generate_kv(model, p, args.max_new, eos) for p in prompts]
    torch.cuda.synchronize(); dt = time.perf_counter() - t
    results["phase2_kv_tok_s"] = sum(map(len, kv)) / dt
    results["phase2"] = compare("phase2 kv cache", ref, kv)

    # Phase 3: static batch with left padding
    sb, _ = generate_static_batch(model, prompts, args.max_new, eos)
    results["phase3"] = compare("phase3 static batch (pad)", ref, sb)

    # Phase 4/5: paged engine, all prompts at once, torch gather path and triton path
    for use_triton in (False, True):
        cfg = EngineConfig(args.model, dtype=args.dtype, num_blocks=512, max_model_len=4096, use_triton=use_triton)
        if use_triton:
            from minivllm.triton_paged import triton_works
            if not triton_works():
                print("  (triton unavailable, skipping)")
                continue
        eng = LLMEngine(cfg, model=model)
        eng.eos_ids = set(eos)
        outs, _ = eng.generate(prompts, SamplingParams(max_tokens=args.max_new))
        key = "paged_triton" if use_triton else "paged_torch"
        results[key] = compare(f"phase4/5 paged ({'triton' if use_triton else 'torch'})", ref, outs)
        del eng
        torch.cuda.empty_cache()

    # Preemption: tiny KV pool forces requests to be evicted and recomputed
    cfg = EngineConfig(args.model, dtype=args.dtype, num_blocks=14, max_model_len=4096, use_triton=False)
    eng = LLMEngine(cfg, model=model)
    eng.eos_ids = set(eos)
    outs, _ = eng.generate(prompts, SamplingParams(max_tokens=args.max_new))
    results["preemptions"] = eng.scheduler.num_preemptions
    results["paged_preempt"] = compare(f"paged w/ {eng.scheduler.num_preemptions} preemptions", ref, outs)

    print(f"  phase1 naive: {results['phase1_naive_tok_s']:.1f} tok/s | "
          f"phase2 kv cache: {results['phase2_kv_tok_s']:.1f} tok/s "
          f"({results['phase2_kv_tok_s'] / results['phase1_naive_tok_s']:.1f}x)")
    out = args.out.format(dtype=args.dtype)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
