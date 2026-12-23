# mini-vLLM

**I wrote an LLM inference server from scratch that serves 62× more tokens per second than a naive server
and 79× more than plain Hugging Face `transformers`, on a 4 GB laptop GPU.**

Qwen2.5-0.5B-Instruct, fp16, 64 concurrent requests (128 input / 64 output tokens), NVIDIA RTX 2050 Laptop 4 GB.
Greedy output matches `transformers` token for token on every code path.

**[Interactive guide: watch the scheduler and memory blocks work](https://luckshayisok.github.io/mini-vllm/)**

![throughput](results/throughput.png)

| server (same GPU, concurrency 32) | output tok/s | TTFT median | TTFT p99 | TPOT median |
|---|---:|---:|---:|---:|
| naive loop (Phase 1)       |  20 | 50,140 ms | 99,056 ms | 49.4 ms |
| `transformers`, 1 at a time |  15 | 67,986 ms | 133,083 ms | 64.8 ms |
| **mini-vLLM (this repo)**  | **962** | **615 ms** | **735 ms** | **23.6 ms** |

The model code, attention, KV cache, paged block allocator, scheduler, sampler, CUDA-graph runner,
Triton kernel and API are all in this repo, about 1,700 lines of Python. The only things borrowed are
PyTorch, the tokenizer and the weights.

## The one idea

Generating a token means reading every weight of the model from GPU memory. For one user the GPU
mostly waits on memory. Put 64 users in the same step and the weights are read once for all 64.
Everything below exists to keep as many requests in each step as memory allows.

## Architecture

```
  HTTP clients (openai SDK, curl, ...)
        │  POST /v1/chat/completions  stream=true
        ▼
┌───────────────┐   ┌─────────────────┐   ┌──────────────────┐   ┌────────────────┐   ┌──────────┐   ┌──────────────┐
│ 1. API        │──▶│ 2. Scheduler    │──▶│ 3. Block         │──▶│ 4. Model       │──▶│5. Sampler│──▶│ 6. Stream    │
│ FastAPI + SSE │   │ waiting queue + │   │    allocator     │   │ Qwen2 in plain │   │ greedy / │   │ per-request  │
│ asyncio.Queue │   │ running set,    │   │ free list of     │   │ PyTorch; paged │   │ temp,    │   │ asyncio.Queue│
│ per request   │   │ re-decided every│   │ 16-token blocks, │   │ attention via  │   │ top-k,   │   │ incremental  │
│               │   │ step; preempts  │   │ block table per  │   │ Triton kernel; │   │ top-p    │   │ detokenizer, │
│               │   │ newest on OOM   │   │ request          │   │ CUDA graphs    │   │          │   │ stop strings │
└───────────────┘   └─────────────────┘   └──────────────────┘   └────────────────┘   └──────────┘   └──────────────┘
        ▲                         engine loop: one background thread, one step() per iteration           │
        └────────────────────────────────────── tokens flow back ────────────────────────────────────────┘
```

| file | what it is |
|---|---|
| [minivllm/model.py](minivllm/model.py) | Qwen2/Llama decoder from scratch: embeddings, RMSNorm, RoPE, GQA, SwiGLU MLP. Loads HF safetensors. |
| [minivllm/attention.py](minivllm/attention.py) | Attention "contexts": no cache, contiguous cache, paged prefill, paged decode. The model never knows how K/V are stored. |
| [minivllm/scheduler.py](minivllm/scheduler.py) | Block allocator and the continuous-batching scheduler with recompute preemption. |
| [minivllm/engine.py](minivllm/engine.py) | Model runner (flat token batches, slot mapping, CUDA-graph capture), sampler, `LLMEngine.step()`. |
| [minivllm/triton_paged.py](minivllm/triton_paged.py) | Phase 8: Triton paged-attention decode kernel, reads K/V straight from blocks. |
| [minivllm/backends.py](minivllm/backends.py) | Engine thread ↔ asyncio bridge, plus the serial naive / `transformers` baselines. |
| [minivllm/server.py](minivllm/server.py) | OpenAI-compatible `/v1/completions`, `/v1/chat/completions`, `/v1/models`, `/stats`. |
| [minivllm/generate.py](minivllm/generate.py) | Phase 1–3 offline loops: naive, KV cache, static batching. |

## Results, phase by phase

Every number below is from the RTX 2050 Laptop (4 GB) this was built on; JSON for each is in [results/](results/).

**Correctness (the rule every phase keeps).** [scripts/check_correctness.py](scripts/check_correctness.py) runs
HF `transformers` greedy, then every path here. fp32 and fp16 both: **6/6 prompts exact** for naive, KV cache,
static batch with left padding, paged (PyTorch gather), paged (Triton + CUDA graphs), and paged with forced
preemptions.

**Phase 2: KV cache size.** 2 (K,V) × 24 layers × 2 KV heads × 64 dims × 2 bytes = **12 KB per token**.
The engine sized its pool to ~4,600–5,700 blocks of 16 tokens (~75–92 k tokens, ~1 GiB) on this card.

**Phase 3: static batching** ([chart](results/phase3_static_batching.png)). 17 → 74 → 296 → 1,079 tok/s at batch
1 → 4 → 16 → 64. Nearly linear: one step costs the same whether it carries 1 row or 64.

**Phase 4: paged KV cache** ([chart](results/phase4_kv_memory.png)). On 200 requests of mixed length:

| scheme | KV memory wasted | requests that fit in 1 GiB |
|---|---:|---:|
| contiguous, reserve `max_model_len` (HF-style) | 73.2% | 42 |
| static batch, reserve batch max | 44.5% | 88 |
| **paged, 16-token blocks** | **1.4%** (8 tokens/request) | **157** |

Measured live inside the engine with 64 requests running: 2.0% waste, always under one block per request.

**Phase 5: continuous batching** ([chart](results/phase5_continuous_batching.png)). 96 requests with output lengths
from 16 to 512, max 32 at a time, same eager PyTorch attention for both:

| | throughput | time to finish a short (≤32 token) request |
|---|---:|---:|
| static batching | 161 tok/s | 66.8 s |
| continuous batching | 278 tok/s (1.7×) | 8.6 s |
| continuous + Triton + CUDA graphs | 692 tok/s (4.3×) | 4.2 s |

**Phase 6: API.** The official `openai` client streams by changing only `base_url`
([scripts/smoke_openai.py](scripts/smoke_openai.py)); **50/50 parallel `curl` streams** complete in 5.3 s
([scripts/parallel_curl.sh](scripts/parallel_curl.sh)); clients that disconnect have their blocks freed at once.

**Phase 7: benchmark.** The chart and table at the top. vLLM itself does not run on native Windows, so its line
is missing here; `WITH_VLLM=1 bash bench/run_all.sh` adds it on Linux (Kaggle or a rented GPU).

**Phase 8: Triton kernel.** One program per (sequence, KV head) walks the block table with an online softmax and
serves all 7 query heads that share the KV head, so each block is read once. Unlike the PyTorch path it has
static shapes, which is what makes CUDA-graph capture possible.

## The bug that taught me the most

After paged attention worked, single-user decode was **8 tok/s** on a 0.5B model. The profiler said the GPU was
idle most of the time. On this laptop (Windows, WDDM driver) each kernel launch costs ~36 µs of CPU time, and one
decode step is ~1,200 tiny kernels (24 layers × norms, projections, RoPE, cache writes, attention, MLP). The
step was bound by Python launching kernels, not by the GPU. Throughput scaled perfectly linearly with batch size,
which is the tell.

The fix vLLM uses: capture the whole decode step once per batch size as a **CUDA graph** and replay it as one
launch. That needs fixed shapes, which the PyTorch gather path does not have (it pads to the longest sequence
in the batch) but the Triton kernel does. Padded graph rows write into a reserved scratch block that the
allocator never hands out. Result: 8 → 65 tok/s for one user, still token-exact.

A second one: my first correctness check failed at the same token on every path at once. All five of my
implementations agreed with each other and disagreed with HF. Qwen's `generation_config.json` sets
`repetition_penalty: 1.1`, which `transformers` applies even with `do_sample=False`.

## Run it

```bash
git clone https://github.com/luckshayisok/mini-vllm.git && cd mini-vllm
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
python -c "from huggingface_hub import snapshot_download as d; d('Qwen/Qwen2.5-0.5B-Instruct', local_dir='models/Qwen2.5-0.5B-Instruct')"

python -m minivllm.server                       # http://127.0.0.1:8000/v1
python scripts/smoke_openai.py                  # official openai client
bash scripts/parallel_curl.sh 50                # 50 parallel SSE streams
python scripts/watch_stats.py                   # live tok/s, KV blocks, GPU memory (for the demo video)
```

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="x")
for chunk in client.chat.completions.create(model="Qwen2.5-0.5B-Instruct", stream=True,
        messages=[{"role": "user", "content": "Explain paged attention in one line."}]):
    print(chunk.choices[0].delta.content or "", end="")
```

Reproduce every number:

```bash
python -m pytest tests -q                                # scheduler / allocator / preemption (CPU)
python scripts/check_correctness.py --dtype float32      # token-for-token vs transformers
python scripts/phase_experiments.py all                  # Phase 3, 4, 5 charts
bash bench/run_all.sh                                    # Phase 7 chart + latency table
```

Or on Kaggle: [notebooks/kaggle_reproduce.ipynb](notebooks/kaggle_reproduce.ipynb) (T4, Run All).

Server flags: `--max-num-seqs`, `--max-num-batched-tokens`, `--block-size`, `--gpu-memory-utilization`,
`--max-model-len`, `--no-triton`, `--backend {engine,naive,hf}`. Other models with the Qwen2/Llama layout
(Qwen2.5-1.5B, Llama-3.2-1B) load with `--model`.

## Why the gap to vLLM exists, and what I'd do next

1. **Chunked prefill mixed with decode.** Today a step is either all-prefill or all-decode, so a burst of new
   prompts pauses everyone's decoding for a step (visible as TPOT rising at concurrency 64).
2. **CUDA graphs or a fused kernel for prefill.** Prefill still runs eagerly and pays the launch tax.
3. **Fused kernels**: RMSNorm + residual, RoPE + cache write, SwiGLU. Fewer launches, fewer memory round-trips.
4. **Prefix caching**: share blocks for identical system prompts with reference counts and copy-on-write.
5. **Swap preemption** to CPU memory instead of recompute, and a smarter victim than "newest".
6. **Run against real vLLM on the same Linux GPU** and add its line to the chart.

## Tests

- [tests/test_scheduler.py](tests/test_scheduler.py): allocator, block accounting, no head-of-line blocking,
  preemption + recompute produces identical output, aborts free blocks, waste under one block. CPU-only.
- [scripts/check_correctness.py](scripts/check_correctness.py): every GPU path vs `transformers`.
