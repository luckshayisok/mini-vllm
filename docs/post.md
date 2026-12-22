# I built a mini vLLM on a 4 GB laptop GPU. It serves 62× more tokens per second than a naive server.

Every AI company pays a GPU bill, and for most of them inference is the biggest line. I wanted to understand
where that money goes, so I wrote an LLM inference server from scratch: my own model code, KV cache, paged
memory, scheduler and an OpenAI-compatible streaming API. No vLLM, no `transformers` model code; just Python,
PyTorch and one Triton kernel.

**The result:** serving Qwen2.5-0.5B on an RTX 2050 laptop GPU (4 GB), 64 users at once, my server produces
1,234 tokens/s. A naive server does 20. Plain Hugging Face `transformers`, one request at a time, does 16.
At 32 concurrent users, median time-to-first-token drops from 68 seconds to 0.6.

[chart: results/throughput.png]

## Why decode is memory-bound

To generate one token, the GPU reads every weight of the model from memory: about 1 GB here. For a single
user it then does very little math with them. So the GPU mostly waits on memory. If 64 users share the same
step, the weights are read once for all 64. Throughput is nearly free to multiply, as long as you can keep
many requests in each step. That is the whole game.

## What stops you from batching: memory

Each token a user has seen needs its attention keys and values cached: 12 KB per token for this model. The
classic approach reserves the maximum possible length for every request up front. On a realistic mix of
request lengths I measured 73% of that memory wasted. Only 42 requests fit in 1 GiB.

PagedAttention fixes this the way an operating system does: split the cache into 16-token blocks, keep a
free list, and give each request a block table that maps its logical positions to physical blocks. Waste
drops to under one block per request (1.4% measured), and 157 requests fit in the same 1 GiB.

## The scheduler

With memory solved, the next waste is time. Static batching makes a batch wait for its slowest member: a
16-token answer stuck next to a 512-token one finishes after 67 seconds. Continuous batching decides the
batch at every step: finished requests leave, waiting ones join, and if blocks run out the newest request is
paused and recomputed later. Same hardware: 1.7× throughput, and short answers return in 8.6 s instead of 67.

## The bug that taught me the most

Once paging worked, a single user got 8 tokens/s. The GPU was idle most of the time. On this laptop each
kernel launch costs about 36 µs of CPU, and one decode step is about 1,200 small kernels. The bottleneck was
Python launching work, not the GPU doing it. The tell: throughput scaled perfectly linearly with batch size.

The fix is what vLLM does: record the whole decode step as a CUDA graph once per batch size, and replay it
as a single launch. That needs fixed tensor shapes, so I wrote a Triton paged-attention kernel that reads
keys and values straight from the blocks via the block table. One user went from 8 to 65 tokens/s.

## Keeping it honest

Every phase had one rule: greedy output must match `transformers` token for token. It does, in fp32 and
fp16, on every path, including when requests are preempted and recomputed. My first check failed on every
path at the same token. The cause was not my code: Qwen's generation config sets a repetition penalty that
`transformers` applies even in greedy mode.

What I'd do next: chunked prefill mixed with decode, fused kernels, prefix caching, and the same benchmark
against real vLLM on a Linux GPU.

Code, charts and a one-click Kaggle notebook: https://github.com/luckshayisok/mini-vllm

#LLM #inference #vLLM #PyTorch #Triton #Qwen #GPU
