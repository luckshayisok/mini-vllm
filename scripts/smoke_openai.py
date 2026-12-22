"""Phase 6 check: the official `openai` client talks to our server by changing only base_url."""
import sys
import time

from openai import OpenAI

base = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000/v1"
client = OpenAI(base_url=base, api_key="not-needed")
model = client.models.list().data[0].id
print(f"model: {model}")

# 1) streaming chat
t0 = time.perf_counter()
first = None
text = ""
stream = client.chat.completions.create(
    model=model, stream=True, max_tokens=80, temperature=0,
    messages=[{"role": "user", "content": "In two sentences, what is a KV cache in an LLM?"}],
    stream_options={"include_usage": True},
)
usage = None
for chunk in stream:
    if chunk.usage:
        usage = chunk.usage
    if chunk.choices and chunk.choices[0].delta.content:
        first = first or time.perf_counter() - t0
        text += chunk.choices[0].delta.content
        print(chunk.choices[0].delta.content, end="", flush=True)
print(f"\n-- streamed chat: TTFT {first * 1000:.0f} ms, usage {usage}")
assert text and usage and usage.completion_tokens > 0

# 2) non-streaming chat
r = client.chat.completions.create(model=model, max_tokens=30, temperature=0,
                                   messages=[{"role": "user", "content": "Say hello in French."}])
print(f"-- chat: {r.choices[0].message.content!r} finish={r.choices[0].finish_reason}")
assert r.choices[0].message.content

# 3) legacy completions + stop string
r = client.completions.create(model=model, prompt="1, 2, 3, 4,", max_tokens=30, temperature=0, stop=["8"])
print(f"-- completion with stop='8': {r.choices[0].text!r} finish={r.choices[0].finish_reason}")
assert "8" not in r.choices[0].text and r.choices[0].finish_reason == "stop"

# 4) sampling path
r = client.chat.completions.create(model=model, max_tokens=40, temperature=0.8, top_p=0.9,
                                   messages=[{"role": "user", "content": "Name a random fruit."}])
print(f"-- sampled: {r.choices[0].message.content!r}")
print("OK: openai client works against", base)
