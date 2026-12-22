| server | tok/s @ 32 | TTFT median (ms) | TTFT p99 (ms) | TPOT median (ms) |
|---|---:|---:|---:|---:|
| naive loop (Phase 1) | 20 | 50,140 | 99,056 | 49.4 |
| transformers, 1 at a time | 15 | 67,986 | 133,083 | 64.8 |
| mini-vLLM (this repo) | 962 | 615 | 735 | 23.6 |

At concurrency 64: mini-vLLM is **61.6x** naive loop (Phase 1).

At concurrency 64: mini-vLLM is **78.7x** transformers, 1 at a time.
