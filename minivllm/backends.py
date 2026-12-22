"""Backends the HTTP layer can stream from.

* EngineBackend   - our continuous-batching engine running in one background thread.
* SerialBackend   - one request at a time (naive Phase-1 loop, or plain HF transformers).
                    These are the baselines for the Phase 7 benchmark.

Every backend exposes:  async for token_id, finish_reason in backend.stream(prompt_ids, params)
"""
from __future__ import annotations

import asyncio
import queue
import threading
import time
import traceback

import torch

from .scheduler import SamplingParams


class EngineBackend:
    """Owns the engine loop. HTTP handlers never touch the GPU directly: they
    drop a request into a thread-safe inbox and read tokens from an asyncio.Queue."""

    name = "minivllm"

    def __init__(self, engine):
        self.engine = engine
        self.inbox: queue.Queue = queue.Queue()
        self.loop: asyncio.AbstractEventLoop | None = None
        self.queues: dict[int, asyncio.Queue] = {}
        self.thread: threading.Thread | None = None
        self._stop = False
        self.metrics = {"started": time.time(), "generated_tokens": 0, "finished_requests": 0,
                        "recent_tok_s": 0.0}

    def start(self):
        self.loop = asyncio.get_running_loop()
        self.thread = threading.Thread(target=self._run, name="engine-loop", daemon=True)
        self.thread.start()

    def shutdown(self):
        self._stop = True
        self.inbox.put(None)

    # ------------------------------------------------------------ engine thread
    def _drain_inbox(self, block: bool):
        try:
            item = self.inbox.get(timeout=0.5) if block else self.inbox.get_nowait()
        except queue.Empty:
            return
        while item is not None:
            kind, payload = item
            if kind == "add":
                prompt_ids, params, fut_q, reply = payload
                try:
                    seq = self.engine.add_request(prompt_ids, params)
                    self.queues[seq.seq_id] = fut_q
                    reply(seq.seq_id, None)
                except Exception as e:  # bad request -> report to the caller
                    reply(None, e)
            elif kind == "abort":
                self.engine.abort(payload)
                self.queues.pop(payload, None)
            try:
                item = self.inbox.get_nowait()
            except queue.Empty:
                item = None

    def _run(self):
        window_t, window_n = time.perf_counter(), 0
        while not self._stop:
            self._drain_inbox(block=not self.engine.has_work())
            if not self.engine.has_work():
                continue
            try:
                outs = self.engine.step()
            except Exception:
                traceback.print_exc()
                # fail every in-flight request rather than hanging clients
                for sid, q in list(self.queues.items()):
                    self.loop.call_soon_threadsafe(q.put_nowait, (None, "error"))
                    self.engine.abort(sid)
                self.queues.clear()
                torch.cuda.empty_cache()
                continue
            batch = []
            for o in outs:
                q = self.queues.get(o.seq.seq_id)
                if q is None:
                    continue
                batch.append((q, (o.token, o.seq.finish_reason if o.finished else None)))
                if o.finished:
                    self.queues.pop(o.seq.seq_id, None)
                    self.metrics["finished_requests"] += 1
            self.metrics["generated_tokens"] += len(outs)
            window_n += len(outs)
            now = time.perf_counter()
            if now - window_t > 1.0:
                self.metrics["recent_tok_s"] = window_n / (now - window_t)
                window_t, window_n = now, 0
            if batch:
                self.loop.call_soon_threadsafe(_deliver, batch)

    # ------------------------------------------------------------ async side
    async def stream(self, prompt_ids: list[int], params: SamplingParams):
        q: asyncio.Queue = asyncio.Queue()
        fut = self.loop.create_future()

        def reply(seq_id, err):
            self.loop.call_soon_threadsafe(_set_future, fut, seq_id, err)

        self.inbox.put(("add", (prompt_ids, params, q, reply)))
        seq_id = await fut
        finished = False
        try:
            while True:
                tok, reason = await q.get()
                if reason == "error":
                    raise RuntimeError("engine error")
                if reason is not None:
                    finished = True
                yield tok, reason
                if finished:
                    return
        finally:
            if not finished:  # client went away or a stop string hit: free its blocks
                self.inbox.put(("abort", seq_id))

    def stats(self) -> dict:
        s = self.engine.scheduler
        return {
            "backend": self.name,
            "running": len(s.running),
            "waiting": len(s.waiting),
            "preemptions": s.num_preemptions,
            "triton": bool(self.engine.cfg.use_triton),
            "kv": s.kv_usage(),
            "gpu_mem_allocated_mb": round(torch.cuda.memory_allocated() / 2**20) if torch.cuda.is_available() else 0,
            **self.metrics,
        }


def _deliver(batch):
    for q, item in batch:
        q.put_nowait(item)


def _set_future(fut, val, err):
    if fut.done():
        return
    if err:
        fut.set_exception(err)
    else:
        fut.set_result(val)


class SerialBackend:
    """Serves one request at a time - what a naive server does.

    mode="naive": our Phase 1 loop (full recompute per token, no KV cache)
    mode="hf":    Hugging Face transformers with its own KV cache, batch size 1
    """

    def __init__(self, mode: str, model_dir: str, eos_ids: set[int], dtype=torch.float16, device="cuda"):
        self.mode = mode
        self.name = f"serial-{mode}"
        self.eos_ids = eos_ids
        self.device = device
        if mode == "naive":
            from .model import CausalLM
            self.model = CausalLM.from_pretrained(model_dir, device=device, dtype=dtype, max_pos=8192)
        else:
            from transformers import AutoModelForCausalLM
            self.model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=dtype).to(device).eval()
        self.lock: asyncio.Lock | None = None
        self.metrics = {"generated_tokens": 0, "finished_requests": 0, "waiting": 0}

    def start(self):
        self.lock = asyncio.Lock()

    def shutdown(self):
        pass

    def _generate(self, prompt_ids, params: SamplingParams, emit, cancelled):
        if self.mode == "naive":
            from .attention import NoCacheContext
            ids = list(prompt_ids)
            with torch.inference_mode():
                for i in range(params.max_tokens):
                    if cancelled.is_set():
                        return
                    x = torch.tensor(ids, device=self.device)
                    h = self.model(x, torch.arange(len(ids), device=self.device), NoCacheContext(1, len(ids)))
                    logits = self.model.compute_logits(h[-1:])
                    tok = _sample_one(logits[0], params)
                    ids.append(tok)
                    done = self._done(tok, i + 1, params)
                    emit(tok, done)
                    if done:
                        return
        else:
            # plain transformers: prefill once, then decode with past_key_values, batch size 1
            with torch.inference_mode():
                x = torch.tensor([prompt_ids], device=self.device)
                out = self.model(input_ids=x, use_cache=True)
                past = out.past_key_values
                logits = out.logits[0, -1].float()
                for i in range(params.max_tokens):
                    if cancelled.is_set():
                        return
                    tok = _sample_one(logits, params)
                    done = self._done(tok, i + 1, params)
                    emit(tok, done)
                    if done:
                        return
                    out = self.model(input_ids=torch.tensor([[tok]], device=self.device),
                                     past_key_values=past, use_cache=True)
                    past = out.past_key_values
                    logits = out.logits[0, -1].float()

    def _done(self, tok, n, params):
        if not params.ignore_eos and (tok in self.eos_ids or tok in params.stop_token_ids):
            return "stop"
        if n >= params.max_tokens:
            return "length"
        return None

    async def stream(self, prompt_ids, params: SamplingParams):
        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue()
        cancelled = threading.Event()
        self.metrics["waiting"] += 1
        async with self.lock:
            self.metrics["waiting"] -= 1

            def emit(tok, reason):
                loop.call_soon_threadsafe(q.put_nowait, (tok, reason))

            task = loop.run_in_executor(None, self._generate, prompt_ids, params, emit, cancelled)
            try:
                while True:
                    get = asyncio.ensure_future(q.get())
                    done, _ = await asyncio.wait({get, task}, return_when=asyncio.FIRST_COMPLETED)
                    if get in done:
                        tok, reason = get.result()
                        self.metrics["generated_tokens"] += 1
                        if reason:  # count before yielding: the consumer may close us right after
                            self.metrics["finished_requests"] += 1
                        yield tok, reason
                        if reason:
                            break
                    else:
                        get.cancel()
                        task.result()  # raise if the worker crashed
                        while not q.empty():
                            tok, reason = q.get_nowait()
                            yield tok, reason
                        break
            finally:
                cancelled.set()
                try:
                    await task
                except Exception:
                    pass

    def stats(self) -> dict:
        return {"backend": self.name, **self.metrics,
                "gpu_mem_allocated_mb": round(torch.cuda.memory_allocated() / 2**20)}


def _sample_one(logits: torch.Tensor, params: SamplingParams) -> int:
    if params.temperature <= 0:
        return int(logits.argmax())
    logits = logits / params.temperature
    if params.top_k > 0:
        kth = logits.topk(params.top_k).values[-1]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    probs = logits.softmax(-1)
    if params.top_p < 1.0:
        sp, order = probs.sort(descending=True)
        drop = (sp.cumsum(0) - sp) > params.top_p
        sp = sp.masked_fill(drop, 0)
        probs = torch.zeros_like(probs).scatter(0, order, sp)
    return int(torch.multinomial(probs, 1))
