"""Turn results/bench_*.json into the headline throughput chart and latency table.

    python bench/plot.py --gpu "RTX 2050 4GB"
"""
import argparse
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ORDER = ["naive", "hf", "minivllm", "vllm"]
NAMES = {"naive": "naive loop (Phase 1)", "hf": "transformers, 1 at a time",
         "minivllm": "mini-vLLM (this repo)", "vllm": "vLLM"}
COLORS = {"naive": "#9aa4ae", "hf": "#57606a", "minivllm": "#2563eb", "vllm": "#d97706"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--gpu", default="")
    ap.add_argument("--latency-at", type=int, default=32)
    args = ap.parse_args()

    runs = {}
    for path in glob.glob(os.path.join(args.results, "bench_*.json")):
        d = json.load(open(path))
        runs[d["label"]] = d
    labels = [l for l in ORDER if l in runs] + sorted(l for l in runs if l not in ORDER)
    if not labels:
        raise SystemExit("no results/bench_*.json found")
    ref = next(iter(runs.values()))

    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=160)
    for l in labels:
        lv = runs[l]["levels"]
        xs = [x["concurrency"] for x in lv]
        ys = [x["output_tok_s"] for x in lv]
        ax.plot(xs, ys, marker="o", lw=2.2 if l == "minivllm" else 1.6, color=COLORS.get(l, "#8250df"),
                label=f"{NAMES.get(l, l)}  ({ys[-1]:,.0f} tok/s at {xs[-1]})")
        if ys[-1] > 0.1 * max(x["output_tok_s"] for r in runs.values() for x in r["levels"]):
            ax.annotate(f"{ys[-1]:,.0f}", (xs[-1], ys[-1]), textcoords="offset points", xytext=(6, 0),
                        va="center", fontsize=8.5, color=COLORS.get(l, "#8250df"))
    allx = sorted({x["concurrency"] for l in labels for x in runs[l]["levels"]})
    ax.set_xscale("log", base=2)
    ax.set_xticks(allx, [str(x) for x in allx])
    ax.set_xlabel("concurrent requests", color="#6e7781")
    ax.set_ylabel("output tokens / s", color="#6e7781")
    title = f"Serving throughput, Qwen2.5-0.5B-Instruct" + (f" on {args.gpu}" if args.gpu else "")
    ax.set_title(title, loc="left", fontsize=11.5, fontweight="bold", color="#1f2328", pad=20)
    ax.text(0, 1.015, f"{ref['input_len']} input / {ref['output_len']} output tokens per request, same GPU",
            transform=ax.transAxes, fontsize=8.5, color="#6e7781", va="bottom")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#eaeef2")
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    out = os.path.join(args.results, "throughput.png")
    fig.savefig(out)
    print(f"wrote {out}")

    # latency table at the chosen concurrency
    lines = [f"| server | tok/s @ {args.latency_at} | TTFT median (ms) | TTFT p99 (ms) | TPOT median (ms) |",
             "|---|---:|---:|---:|---:|"]
    for l in labels:
        lv = {x["concurrency"]: x for x in runs[l]["levels"]}
        x = lv.get(args.latency_at)
        if not x:
            continue
        lines.append(f"| {NAMES.get(l, l)} | {x['output_tok_s']:,.0f} | {x['ttft_ms_median']:,.0f} | "
                     f"{x['ttft_ms_p99']:,.0f} | {x['tpot_ms_median']:.1f} |")
    # speedup summary
    if "minivllm" in runs:
        mv = {x["concurrency"]: x["output_tok_s"] for x in runs["minivllm"]["levels"]}
        for base in ("naive", "hf"):
            if base in runs:
                bv = {x["concurrency"]: x["output_tok_s"] for x in runs[base]["levels"]}
                c = max(set(mv) & set(bv))
                lines.append(f"\nAt concurrency {c}: mini-vLLM is **{mv[c] / bv[c]:.1f}x** {NAMES[base]}.")
    table = "\n".join(lines)
    with open(os.path.join(args.results, "latency_table.md"), "w") as f:
        f.write(table + "\n")
    print(table)


if __name__ == "__main__":
    main()
