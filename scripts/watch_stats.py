"""Live terminal dashboard for the demo video: tokens/s, running/waiting, KV blocks, GPU memory.

    python scripts/watch_stats.py [http://127.0.0.1:8000]
"""
import shutil
import subprocess
import sys
import time

import httpx

base = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000").rstrip("/")


def gpu_mem():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=2).stdout
        used, total, util = (int(x) for x in out.strip().split(", "))
        return used, total, util
    except Exception:
        return 0, 0, 0


def bar(frac, width):
    n = int(frac * width)
    return "#" * n + "." * (width - n)


while True:
    try:
        s = httpx.get(base + "/stats", timeout=2).json()
    except Exception as e:
        print(f"\r waiting for server... ({type(e).__name__})", end="", flush=True)
        time.sleep(1)
        continue
    used, total, util = gpu_mem()
    w = max(20, shutil.get_terminal_size().columns - 40)
    kv = s.get("kv", {})
    kvf = kv.get("blocks_used", 0) / max(kv.get("blocks_total", 1), 1)
    lines = [
        f" mini-vLLM  {s.get('backend', '')}   triton={s.get('triton')}",
        f" throughput   {s.get('recent_tok_s', 0):8.0f} tok/s   total {s.get('generated_tokens', 0):,} tokens",
        f" requests     running {s.get('running', 0):4}   waiting {s.get('waiting', 0):4}   "
        f"done {s.get('finished_requests', 0):,}   preempted {s.get('preemptions', 0)}",
        f" KV blocks    [{bar(kvf, w)}] {kv.get('blocks_used', 0)}/{kv.get('blocks_total', 0)}"
        f"  waste {kv.get('waste_frac', 0) * 100:4.1f}%",
        f" GPU memory   [{bar(used / max(total, 1), w)}] {used}/{total} MiB  util {util}%",
    ]
    sys.stdout.write("\x1b[2J\x1b[H" + "\n".join(lines) + "\n")
    sys.stdout.flush()
    time.sleep(0.5)
