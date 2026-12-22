"""Phase 7: load-test any OpenAI-compatible server (ours, the baselines, or real vLLM).

Sends the same random-token prompts at a fixed concurrency and measures
output throughput, TTFT (time to first token) and TPOT (time per output token),
like `vllm bench serve`.

    python bench/bench_serve.py --base-url http://127.0.0.1:8000 --label minivllm \
        --concurrency 1 8 32 64 --input-len 128 --output-len 128
"""
import argparse
import asyncio
import json
import os
import random
import statistics
import time

import httpx


async def one_request(client, url, model, prompt_ids, out_len):
    payload = {"model": model, "prompt": prompt_ids, "max_tokens": out_len, "temperature": 0.0,
               "ignore_eos": True, "stream": True, "stream_options": {"include_usage": True}}
    t0 = time.perf_counter()
    ttft = None
    n_tokens = 0
    chunks = 0
    async with client.stream("POST", url, json=payload) as r:
        r.raise_for_status()
        async for line in r.aiter_lines():
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                break
            obj = json.loads(data)
            if obj.get("usage"):
                n_tokens = obj["usage"]["completion_tokens"]
            if obj.get("choices"):
                chunks += 1
                if ttft is None:
                    ttft = time.perf_counter() - t0
    latency = time.perf_counter() - t0
    n_tokens = n_tokens or chunks
    tpot = (latency - ttft) / (n_tokens - 1) if n_tokens > 1 and ttft else 0.0
    return {"ttft": ttft or latency, "latency": latency, "tokens": n_tokens, "tpot": tpot}


async def run_level(base_url, model, prompts, out_len, concurrency):
    url = base_url.rstrip("/") + "/v1/completions"
    sem = asyncio.Semaphore(concurrency)
    limits = httpx.Limits(max_connections=concurrency + 4, max_keepalive_connections=concurrency + 4)
    async with httpx.AsyncClient(timeout=httpx.Timeout(3600.0), limits=limits) as client:
        async def worker(p):
            async with sem:
                return await one_request(client, url, model, p, out_len)

        t0 = time.perf_counter()
        results = await asyncio.gather(*(worker(p) for p in prompts))
        wall = time.perf_counter() - t0
    toks = sum(r["tokens"] for r in results)

    def pct(xs, q):
        xs = sorted(xs)
        return xs[min(len(xs) - 1, int(q * len(xs)))]

    ttft = [r["ttft"] * 1000 for r in results]
    tpot = [r["tpot"] * 1000 for r in results if r["tpot"] > 0]
    return {
        "concurrency": concurrency, "requests": len(results), "wall_s": wall,
        "output_tokens": toks, "output_tok_s": toks / wall, "req_s": len(results) / wall,
        "ttft_ms_mean": statistics.mean(ttft), "ttft_ms_median": statistics.median(ttft), "ttft_ms_p99": pct(ttft, 0.99),
        "tpot_ms_mean": statistics.mean(tpot) if tpot else 0, "tpot_ms_median": statistics.median(tpot) if tpot else 0,
        "tpot_ms_p99": pct(tpot, 0.99) if tpot else 0,
    }


async def main_async(args):
    async with httpx.AsyncClient() as c:
        models = (await c.get(args.base_url.rstrip("/") + "/v1/models")).json()
    model = args.model or models["data"][0]["id"]
    rng = random.Random(args.seed)
    out = {"label": args.label, "base_url": args.base_url, "model": model,
           "input_len": args.input_len, "output_len": args.output_len, "levels": []}
    for conc in args.concurrency:
        n = args.num_prompts or max(args.min_prompts, conc * args.prompts_per_slot)
        prompts = [[rng.randrange(100, 150000) for _ in range(args.input_len)] for _ in range(n)]
        # warm up (first request compiles kernels etc.)
        await run_level(args.base_url, model, prompts[:1], 8, 1)
        res = await run_level(args.base_url, model, prompts, args.output_len, conc)
        out["levels"].append(res)
        print(f"[{args.label}] conc {conc:>3}: {res['output_tok_s']:8.1f} tok/s | "
              f"TTFT {res['ttft_ms_median']:8.1f} ms | TPOT {res['tpot_ms_median']:6.1f} ms | "
              f"{res['requests']} reqs in {res['wall_s']:.1f}s", flush=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"wrote {args.out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--label", required=True)
    ap.add_argument("--model", default=None)
    ap.add_argument("--concurrency", type=int, nargs="+", default=[1, 8, 32, 64])
    ap.add_argument("--input-len", type=int, default=128)
    ap.add_argument("--output-len", type=int, default=128)
    ap.add_argument("--num-prompts", type=int, default=None, help="fixed count per level")
    ap.add_argument("--prompts-per-slot", type=int, default=2)
    ap.add_argument("--min-prompts", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    args.out = args.out or f"results/bench_{args.label}.json"
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
