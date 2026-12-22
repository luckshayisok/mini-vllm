"""Offline experiments for Phases 3, 4 and 5 (no HTTP), each writing a chart + JSON.

  phase3  tokens/s vs static batch size (1, 4, 16, 64): decode is memory-bound
  phase4  KV memory: contiguous reservation vs paged blocks, and how many requests fit
  phase5  static batching vs continuous batching on a mixed-length workload

    python scripts/phase_experiments.py all
"""
import argparse
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from minivllm.engine import EngineConfig, LLMEngine
from minivllm.generate import generate_static_batch
from minivllm.model import CausalLM
from minivllm.scheduler import SamplingParams

OUT = "results"
INK, MUTED, ACCENT, ACCENT2 = "#1f2328", "#6e7781", "#2563eb", "#d97706"


def style(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", fontsize=12, color=INK, fontweight="bold")
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#d0d7de")
    ax.tick_params(colors=MUTED)
    ax.grid(axis="y", color="#eaeef2")
    ax.set_axisbelow(True)


def rand_prompt(n, rng):
    return [rng.randrange(100, 150000) for _ in range(n)]


def gpu_name():
    return torch.cuda.get_device_name(0)


# --------------------------------------------------------------- phase 3
def phase3(model, args):
    rng = random.Random(0)
    res = []
    for bs in (1, 4, 16, 64):
        prompts = [rand_prompt(args.prompt_len, rng) for _ in range(bs)]
        generate_static_batch(model, prompts[:1], 4)  # warmup
        torch.cuda.synchronize()
        t = time.perf_counter()
        outs, st = generate_static_batch(model, prompts, args.gen_len, stop_at_eos=False)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t
        n = sum(map(len, outs))
        res.append({"batch": bs, "tok_s": n / dt, "seconds": dt})
        print(f"[phase3] batch {bs:>3}: {n / dt:8.1f} tok/s")
    fig, ax = plt.subplots(figsize=(6.4, 3.8), dpi=150)
    xs = [r["batch"] for r in res]
    ys = [r["tok_s"] for r in res]
    ax.plot(xs, ys, marker="o", color=ACCENT, lw=2)
    for x, y in zip(xs, ys):
        ax.annotate(f"{y:,.0f}", (x, y), textcoords="offset points", xytext=(0, 8), ha="center", color=INK, fontsize=9)
    ax.set_xscale("log", base=2)
    ax.set_xticks(xs, [str(x) for x in xs])
    style(ax, f"Static batching: throughput vs batch size ({gpu_name()})", "batch size", "output tokens / s")
    fig.tight_layout()
    fig.savefig(f"{OUT}/phase3_static_batching.png")
    return res


# --------------------------------------------------------------- phase 4
def phase4(model, args):
    """Same mixed workload; how much KV memory does each scheme hold, and how many requests fit?"""
    rng = random.Random(1)
    cfg = model.cfg
    per_tok = cfg.kv_bytes_per_token(torch.float16)
    max_model_len = 2048
    reqs = [(rng.randint(32, 512), rng.randint(16, 512)) for _ in range(200)]  # (prompt, output)
    used = sum(p + o for p, o in reqs)
    # contiguous, HF-style: each request reserves its max possible length up front
    contiguous = len(reqs) * max_model_len
    # static batch of 16: every row reserves max(prompt in batch) + max_new_tokens (512)
    static = 0
    for i in range(0, len(reqs), 16):
        b = reqs[i:i + 16]
        static += len(b) * (max(p for p, _ in b) + 512)
    bs = 16
    paged = sum(-(-(p + o) // bs) * bs for p, o in reqs)
    budget_tokens = (1 << 30) // per_tok  # what fits in 1 GiB of KV
    avg = used / len(reqs)
    fit = {
        "contiguous (reserve max_model_len)": budget_tokens // max_model_len,
        "static batch (reserve batch max)": int(budget_tokens / (static / len(reqs))),
        "paged (16-token blocks)": int(budget_tokens / (paged / len(reqs))),
    }
    res = {
        "kv_bytes_per_token": per_tok,
        "tokens_used": used,
        "waste_contiguous": 1 - used / contiguous,
        "waste_static": 1 - used / static,
        "waste_paged": 1 - used / paged,
        "avg_paged_waste_tokens_per_req": (paged - used) / len(reqs),
        "requests_fit_in_1GiB": fit,
        "avg_request_tokens": avg,
    }
    print(f"[phase4] KV/token = {per_tok} B; waste contiguous {res['waste_contiguous']:.1%}, "
          f"static {res['waste_static']:.1%}, paged {res['waste_paged']:.1%} "
          f"({res['avg_paged_waste_tokens_per_req']:.1f} tokens/request)")
    for k, v in fit.items():
        print(f"         fits in 1 GiB: {k:<38} {v}")

    # live check from the engine itself: waste with real requests in flight
    eng = LLMEngine(EngineConfig(args.model, num_blocks=2048, use_triton=False), model=model)
    for p, o in reqs[:64]:
        eng.add_request(rand_prompt(p, rng), SamplingParams(max_tokens=o, ignore_eos=True))
    samples = []
    for _ in range(120):
        eng.step()
        u = eng.scheduler.kv_usage()
        if u["blocks_used"]:
            samples.append(u["waste_frac"])
    res["engine_live_waste_mean"] = sum(samples) / len(samples)
    print(f"[phase4] live engine waste (64 requests running): {res['engine_live_waste_mean']:.2%}")
    while eng.has_work():
        eng.step()
    del eng
    torch.cuda.empty_cache()

    fig, ax = plt.subplots(figsize=(6.4, 3.4), dpi=150)
    names = list(fit.keys())
    vals = list(fit.values())
    colors = [MUTED, MUTED, ACCENT]
    bars = ax.barh(names, vals, color=colors)
    for b, v in zip(bars, vals):
        ax.text(v, b.get_y() + b.get_height() / 2, f"  {v}", va="center", color=INK, fontsize=9)
    ax.invert_yaxis()
    style(ax, "", "concurrent requests", "")
    fig.suptitle("Requests whose KV cache fits in 1 GiB (Qwen2.5-0.5B, fp16)", x=0.02, ha="left",
                 fontsize=12, color=INK, fontweight="bold")
    ax.grid(axis="x", color="#eaeef2")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(f"{OUT}/phase4_kv_memory.png")
    return res


# --------------------------------------------------------------- phase 5
def phase5(model, args):
    """N requests with very mixed output lengths, all queued at t=0."""
    rng = random.Random(2)
    n = args.p5_requests
    reqs = [(rand_prompt(rng.randint(32, 256), rng), rng.choice([16, 32, 64, 128, 256, 512])) for _ in range(n)]
    total_out = sum(o for _, o in reqs)
    B = args.p5_batch

    # static: batches of B in arrival order; each batch runs until its longest request is done
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    lat_static = []
    for i in range(0, n, B):
        batch = reqs[i:i + B]
        generate_static_batch(model, [p for p, _ in batch], max(o for _, o in batch), stop_at_eos=False)
        torch.cuda.synchronize()
        done = time.perf_counter() - t0
        lat_static += [done] * len(batch)  # nobody in the batch returns before the slowest
    t_static = time.perf_counter() - t0

    # continuous: our engine, same max concurrency. First with the same eager PyTorch
    # attention as static (isolates the scheduler), then with Triton + CUDA graphs.
    runs = {}
    for label, triton in (("continuous", False), ("continuous_fast", True)):
        if triton and not args.triton:
            continue
        eng = LLMEngine(EngineConfig(args.model, max_num_seqs=B, use_triton=triton), model=model)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        seqs = [eng.add_request(p, SamplingParams(max_tokens=o, ignore_eos=True)) for p, o in reqs]
        while eng.has_work():
            eng.step()
        torch.cuda.synchronize()
        runs[label] = (time.perf_counter() - t0, [s.finish_time - t0 for s in seqs])
        del eng
        torch.cuda.empty_cache()
    t_cont, lat_cont = runs["continuous"]
    short = [i for i, (_, o) in enumerate(reqs) if o <= 32]
    res = {
        "requests": n, "max_concurrency": B, "output_tokens": total_out,
        "static_tok_s": total_out / t_static, "continuous_tok_s": total_out / t_cont,
        "static_mean_latency": sum(lat_static) / n, "continuous_mean_latency": sum(lat_cont) / n,
        "static_short_req_latency": sum(lat_static[i] for i in short) / max(len(short), 1),
        "continuous_short_req_latency": sum(lat_cont[i] for i in short) / max(len(short), 1),
    }
    if "continuous_fast" in runs:
        tf, lf = runs["continuous_fast"]
        res["continuous_fast_tok_s"] = total_out / tf
        res["continuous_fast_short_req_latency"] = sum(lf[i] for i in short) / max(len(short), 1)
    print(f"[phase5] static {res['static_tok_s']:.0f} tok/s vs continuous {res['continuous_tok_s']:.0f} tok/s "
          f"({res['continuous_tok_s'] / res['static_tok_s']:.2f}x); short-request latency "
          f"{res['static_short_req_latency']:.1f}s -> {res['continuous_short_req_latency']:.1f}s")
    plot_phase5(res, gpu_name())
    return res


def plot_phase5(res, gpu):
    n, B = res["requests"], res["max_concurrency"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), dpi=150)
    ax = axes[0]
    names = ["static", "continuous"] + (["+ triton\n+ cuda graphs"] if "continuous_fast_tok_s" in res else [])
    cols = [MUTED, ACCENT, ACCENT2][:len(names)]
    vals = [res["static_tok_s"], res["continuous_tok_s"], res.get("continuous_fast_tok_s")][:len(names)]
    bars = ax.bar(names, vals, color=cols, width=0.6)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:,.0f}", ha="center", va="bottom", color=INK, fontsize=9)
    style(ax, "Throughput", "", "output tokens / s")
    ax = axes[1]
    vals = [res["static_short_req_latency"], res["continuous_short_req_latency"],
            res.get("continuous_fast_short_req_latency")][:len(names)]
    bars = ax.bar(names, vals, color=cols, width=0.6)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.1f}s", ha="center", va="bottom", color=INK, fontsize=9)
    style(ax, "Latency of short (\u226432 tok) requests", "", "seconds to finish")
    fig.suptitle(f"{n} mixed-length requests, max {B} at once ({gpu})", x=0.02, ha="left",
                 fontsize=10, color=MUTED)
    fig.tight_layout()
    fig.savefig(f"{OUT}/phase5_continuous_batching.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=["phase3", "phase4", "phase5", "all", "replot5"])
    ap.add_argument("--model", default="models/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--prompt-len", type=int, default=128)
    ap.add_argument("--gen-len", type=int, default=128)
    ap.add_argument("--p5-requests", type=int, default=96)
    ap.add_argument("--p5-batch", type=int, default=32)
    ap.add_argument("--no-triton", dest="triton", action="store_false")
    args = ap.parse_args()
    if args.which == "replot5":
        d = json.load(open(f"{OUT}/phase_experiments.json"))
        plot_phase5(d["phase5"], d["gpu"])
        return
    if args.triton:
        from minivllm.triton_paged import triton_works
        args.triton = triton_works()
    os.makedirs(OUT, exist_ok=True)
    model = CausalLM.from_pretrained(args.model, dtype=torch.float16, max_pos=4096)
    path = f"{OUT}/phase_experiments.json"
    allres = json.load(open(path)) if os.path.exists(path) else {}
    for name, fn in (("phase3", phase3), ("phase4", phase4), ("phase5", phase5)):
        if args.which in (name, "all"):
            allres[name] = fn(model, args)
            allres["gpu"] = gpu_name()
            json.dump(allres, open(path, "w"), indent=2)


if __name__ == "__main__":
    main()
