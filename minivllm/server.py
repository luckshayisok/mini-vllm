"""Phase 6: OpenAI-compatible HTTP API (FastAPI + Server-Sent Events).

    python -m minivllm.server --model models/Qwen2.5-0.5B-Instruct            # our engine
    python -m minivllm.server --model ... --backend naive --port 8001        # Phase-1 baseline
    python -m minivllm.server --model ... --backend hf    --port 8002        # transformers baseline

Routes: GET /v1/models, POST /v1/completions, POST /v1/chat/completions,
        GET /health, GET /stats
"""
from __future__ import annotations

import argparse
import json
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from .scheduler import SamplingParams
from .utils import chat_ids


# ----------------------------------------------------------- request models
class CompletionRequest(BaseModel):
    model: str | None = None
    prompt: str | list[str] | list[int] | list[list[int]]
    max_tokens: int | None = 16
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = -1
    n: int = 1
    stream: bool = False
    stop: str | list[str] | None = None
    seed: int | None = None
    ignore_eos: bool = False          # vLLM extension, used by benchmarks
    stream_options: dict | None = None
    echo: bool = False


class ChatMessage(BaseModel):
    role: str
    content: str | list[dict[str, Any]] | None = ""


class ChatRequest(BaseModel):
    model: str | None = None
    messages: list[ChatMessage]
    max_tokens: int | None = None
    max_completion_tokens: int | None = None
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = -1
    n: int = 1
    stream: bool = False
    stop: str | list[str] | None = None
    seed: int | None = None
    ignore_eos: bool = False
    stream_options: dict | None = None


# ----------------------------------------------------------- detokenizer
class IncrementalDetokenizer:
    """Turns a growing list of token ids into text deltas without splitting
    multi-byte characters (a token can end halfway through a UTF-8 sequence)."""

    def __init__(self, tokenizer):
        self.tok = tokenizer
        self.ids: list[int] = []
        self.prefix_off = 0
        self.read_off = 0
        self.text = ""

    def add(self, token_id: int) -> str:
        self.ids.append(token_id)
        prefix = self.tok.decode(self.ids[self.prefix_off:self.read_off], skip_special_tokens=True)
        full = self.tok.decode(self.ids[self.prefix_off:], skip_special_tokens=True)
        if len(full) > len(prefix) and not full.endswith("\ufffd"):
            delta = full[len(prefix):]
            self.prefix_off = self.read_off
            self.read_off = len(self.ids)
            self.text += delta
            return delta
        return ""


def _find_stop(text: str, stops: list[str]) -> int:
    idx = [text.find(s) for s in stops if s]
    idx = [i for i in idx if i >= 0]
    return min(idx) if idx else -1


# ----------------------------------------------------------- app factory
def build_app(backend, tokenizer, model_name: str, max_model_len: int = 4096) -> FastAPI:
    eos = {tokenizer.eos_token_id}
    for t in ("<|im_end|>", "<|endoftext|>", "<|eot_id|>"):
        tid = tokenizer.convert_tokens_to_ids(t)
        if isinstance(tid, int) and tid != tokenizer.unk_token_id and tid is not None:
            eos.add(tid)
    eos.discard(None)
    if hasattr(backend, "engine"):
        backend.engine.eos_ids = eos
    else:
        backend.eos_ids = eos

    @asynccontextmanager
    async def lifespan(app):
        backend.start()
        yield
        backend.shutdown()

    app = FastAPI(title="mini-vLLM", lifespan=lifespan)

    def params_from(req, max_tokens: int | None) -> SamplingParams:
        if max_tokens is None:
            max_tokens = 1024
        return SamplingParams(max_tokens=max(1, max_tokens), temperature=req.temperature,
                              top_p=req.top_p, top_k=req.top_k, ignore_eos=req.ignore_eos)

    def encode_prompt(prompt) -> list[int]:
        if isinstance(prompt, str):
            return tokenizer.encode(prompt)
        if isinstance(prompt, list) and prompt and isinstance(prompt[0], int):
            return list(prompt)
        if isinstance(prompt, list) and len(prompt) == 1:
            return encode_prompt(prompt[0])
        raise HTTPException(400, "send one prompt per request (string or list of token ids)")

    async def run(prompt_ids, params, stops):
        """Yield (delta_text, finish_reason, n_tokens) as tokens arrive."""
        if len(prompt_ids) + 1 > max_model_len:
            raise HTTPException(400, f"prompt is {len(prompt_ids)} tokens; max_model_len={max_model_len}")
        detok = IncrementalDetokenizer(tokenizer)
        sent = 0
        n = 0
        gen = backend.stream(prompt_ids, params)
        try:
            async for tok, reason in gen:
                n += 1
                if reason == "stop" and tok in eos:
                    pass  # don't print the end-of-turn token
                else:
                    detok.add(tok)
                text = detok.text
                if stops:
                    cut = _find_stop(text, stops)
                    if cut >= 0:
                        yield text[sent:cut], "stop", n
                        return
                    # hold back text that might be the start of a stop string
                    hold = max((len(s) - 1 for s in stops), default=0)
                    safe = max(sent, len(text) - hold) if not reason else len(text)
                else:
                    safe = len(text)
                if safe > sent or reason:
                    yield text[sent:safe], reason, n
                    sent = safe
                if reason:
                    return
        finally:
            await gen.aclose()

    def usage(p, c):
        return {"prompt_tokens": p, "completion_tokens": c, "total_tokens": p + c}

    def norm_stops(stop):
        return [stop] if isinstance(stop, str) else list(stop or [])

    # ------------------------------------------------------------- routes
    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.get("/stats")
    async def stats():
        return backend.stats()

    @app.get("/v1/models")
    async def models():
        return {"object": "list", "data": [{"id": model_name, "object": "model", "owned_by": "minivllm",
                                            "created": int(time.time()), "max_model_len": max_model_len}]}

    @app.post("/v1/completions")
    async def completions(req: CompletionRequest, request: Request):
        if req.n != 1:
            raise HTTPException(400, "only n=1 is supported")
        prompt_ids = encode_prompt(req.prompt)
        params = params_from(req, req.max_tokens)
        stops = norm_stops(req.stop)
        rid = f"cmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())
        include_usage = bool(req.stream_options and req.stream_options.get("include_usage"))

        def chunk(text, reason):
            return {"id": rid, "object": "text_completion", "created": created, "model": model_name,
                    "choices": [{"index": 0, "text": text, "logprobs": None, "finish_reason": reason}]}

        if req.stream:
            async def sse():
                n = 0
                async for delta, reason, n in run(prompt_ids, params, stops):
                    if await request.is_disconnected():
                        return
                    yield f"data: {json.dumps(chunk(delta, reason))}\n\n"
                if include_usage:
                    u = {"id": rid, "object": "text_completion", "created": created, "model": model_name,
                         "choices": [], "usage": usage(len(prompt_ids), n)}
                    yield f"data: {json.dumps(u)}\n\n"
                yield "data: [DONE]\n\n"
            return StreamingResponse(sse(), media_type="text/event-stream")

        text, reason, n = "", None, 0
        async for delta, reason, n in run(prompt_ids, params, stops):
            text += delta
        body = chunk(text, reason)
        body["usage"] = usage(len(prompt_ids), n)
        return JSONResponse(body)

    @app.post("/v1/chat/completions")
    async def chat(req: ChatRequest, request: Request):
        if req.n != 1:
            raise HTTPException(400, "only n=1 is supported")
        msgs = []
        for m in req.messages:
            content = m.content
            if isinstance(content, list):  # [{"type":"text","text":...}]
                content = "".join(p.get("text", "") for p in content if p.get("type") == "text")
            msgs.append({"role": m.role, "content": content or ""})
        prompt_ids = chat_ids(tokenizer, msgs)
        params = params_from(req, req.max_completion_tokens or req.max_tokens)
        stops = norm_stops(req.stop)
        rid = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())
        include_usage = bool(req.stream_options and req.stream_options.get("include_usage"))

        def chunk(delta: dict, reason):
            return {"id": rid, "object": "chat.completion.chunk", "created": created, "model": model_name,
                    "choices": [{"index": 0, "delta": delta, "logprobs": None, "finish_reason": reason}]}

        if req.stream:
            async def sse():
                yield f"data: {json.dumps(chunk({'role': 'assistant', 'content': ''}, None))}\n\n"
                n = 0
                async for delta, reason, n in run(prompt_ids, params, stops):
                    if await request.is_disconnected():
                        return
                    if delta:
                        yield f"data: {json.dumps(chunk({'content': delta}, None))}\n\n"
                    if reason:
                        yield f"data: {json.dumps(chunk({}, reason))}\n\n"
                if include_usage:
                    u = {"id": rid, "object": "chat.completion.chunk", "created": created, "model": model_name,
                         "choices": [], "usage": usage(len(prompt_ids), n)}
                    yield f"data: {json.dumps(u)}\n\n"
                yield "data: [DONE]\n\n"
            return StreamingResponse(sse(), media_type="text/event-stream")

        text, reason, n = "", None, 0
        async for delta, reason, n in run(prompt_ids, params, stops):
            text += delta
        return JSONResponse({
            "id": rid, "object": "chat.completion", "created": created, "model": model_name,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                         "logprobs": None, "finish_reason": reason}],
            "usage": usage(len(prompt_ids), n),
        })

    return app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--served-name", default=None)
    ap.add_argument("--backend", choices=["engine", "naive", "hf"], default="engine")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.80)
    ap.add_argument("--num-blocks", type=int, default=None)
    ap.add_argument("--max-num-seqs", type=int, default=128)
    ap.add_argument("--max-num-batched-tokens", type=int, default=2048)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--no-triton", action="store_true")
    args = ap.parse_args()

    import os

    import torch
    import uvicorn
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    name = args.served_name or os.path.basename(os.path.normpath(args.model))
    if args.backend == "engine":
        from .backends import EngineBackend
        from .engine import EngineConfig, LLMEngine
        cfg = EngineConfig(args.model, dtype=args.dtype, block_size=args.block_size,
                           gpu_memory_utilization=args.gpu_memory_utilization, num_blocks=args.num_blocks,
                           max_num_seqs=args.max_num_seqs, max_num_batched_tokens=args.max_num_batched_tokens,
                           max_model_len=args.max_model_len, use_triton=False if args.no_triton else None)
        engine = LLMEngine(cfg)
        kv_tok = engine.num_blocks * args.block_size
        print(f"[minivllm] KV cache: {engine.num_blocks} blocks x {args.block_size} = {kv_tok:,} tokens "
              f"({engine.pool.bytes() / 2**30:.2f} GiB), triton={cfg.use_triton}")
        backend = EngineBackend(engine)
    else:
        from .backends import SerialBackend
        backend = SerialBackend(args.backend, args.model, set(), dtype=getattr(torch, args.dtype))
    app = build_app(backend, tokenizer, name, args.max_model_len)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
