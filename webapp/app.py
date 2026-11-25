"""Flask backend for the vLLM base-vs-PR EAGLE-3 demo.

Routes:
  GET  /                         -> index.html
  GET  /story                    -> JSON {text}  (fixed ~10k token story, static file)
  POST /chat/{side}              -> streams an OpenAI chat completion from the
                                     given side (base|pr) back as SSE text.
  POST /load/{side}/start        -> start dummy-load generator for a side
  POST /load/{side}/stop         -> stop dummy-load generator for a side
  GET  /load/{side}/status       -> JSON status of the load generator

`side` is "base" or "pr". The corresponding vLLM server URL is read from the
VLLM_BASE_URL / VLLM_PR_URL env vars.
"""

import asyncio
import json
import os
import time
import uuid

import httpx
from flask import Flask, Response, jsonify, render_template, request, stream_with_context

app = Flask(__name__, static_folder="static", static_url_path="", template_folder="templates")

# Qwen3 tokenizer for accurate live token counting
from transformers import AutoTokenizer
_tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B-FP8")

# Fixed context stories (static files, generated once with a fixed seed)
_STORY_DIR = os.path.dirname(__file__)
_STORIES = {}
for _size in ("8k", "16k"):
    with open(os.path.join(_STORY_DIR, f"story_{_size}.txt"), encoding="utf-8") as _f:
        _STORIES[_size] = _f.read()

SIDES = {
    "base": os.environ.get("VLLM_BASE_URL", "http://vllm_base:8001"),
    "pr": os.environ.get("VLLM_PR_URL", "http://vllm_pr:8002"),
}

# Track running load-generator tasks per side: side -> {"task": asyncio.Task, "count": int, "running": bool}
_load_state: dict[str, dict] = {s: {"running": False, "count": 0, "task": None} for s in SIDES}


# ---------------------------------------------------------------------------
# Static / page
# ---------------------------------------------------------------------------
@app.get("/")
def index():
    return render_template("index.html")


@app.get("/story/<size>")
def get_story(size: str):
    if size not in _STORIES:
        return jsonify({"error": f"unknown size '{size}', expected 8k or 16k"}), 400
    return jsonify({"text": _STORIES[size]})


# ---------------------------------------------------------------------------
# Chat streaming proxy
# ---------------------------------------------------------------------------
@app.post("/chat/<side>")
def chat(side: str):
    if side not in SIDES:
        return jsonify({"error": "unknown side"}), 400

    body = request.get_json(force=True)
    upstream_url = f"{SIDES[side]}/v1/chat/completions"
    max_tok = int(body.get("max_tokens", 1024))
    payload = {
        "model": "Qwen/Qwen3-8B-FP8",
        "messages": body.get("messages", []),
        "max_tokens": max_tok,
        "min_tokens": max_tok,
        "temperature": body.get("temperature", 0.7),
        "stream": True,
        "stream_options": {"include_usage": True},
    }

    def _stream():
        accumulated = ""
        try:
            with httpx.Client(timeout=httpx.Timeout(120.0, connect=10.0)) as client:
                with client.stream("POST", upstream_url, json=payload) as resp:
                    resp.raise_for_status()
                    for line in resp.iter_lines():
                        if not line:
                            continue
                        if line.startswith("data: "):
                            chunk = line[6:]
                            if chunk.strip() == "[DONE]":
                                yield "data: [DONE]\n\n"
                                break
                            try:
                                data = json.loads(chunk)
                                # Final usage chunk (include_usage=True): forward true token counts
                                usage = data.get("usage")
                                if usage:
                                    yield f"data: {json.dumps({'usage': usage})}\n\n"
                                choices = data.get("choices") or []
                                if not choices:
                                    continue
                                delta = choices[0].get("delta", {})
                                text = delta.get("content", "")
                                if text:
                                    accumulated += text
                                    tok_count = len(_tokenizer.encode(accumulated))
                                    yield f"data: {json.dumps({'text': text, 'tokens': tok_count})}\n\n"
                            except json.JSONDecodeError:
                                continue
        except Exception as e:
            # Send a proper SSE error so the browser doesn't see a dead connection
            yield f"data: {json.dumps({'error': str(e)})}\n\n"
            yield "data: [DONE]\n\n"

    return Response(
        stream_with_context(_stream()),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ---------------------------------------------------------------------------
# Dummy load generator
# ---------------------------------------------------------------------------
async def _dummy_request(client: httpx.AsyncClient, url: str) -> None:
    """Issue one dummy chat request: 1 input token, min 1024 output tokens."""
    payload = {
        "model": "Qwen/Qwen3-8B-FP8",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 1024,
        "min_tokens": 1024,
        "temperature": 0.0,
        "stream": True,
    }
    try:
        async with client.stream("POST", f"{url}/v1/chat/completions", json=payload) as resp:
            # Consume the stream to keep the request in flight
            async for _ in resp.aiter_lines():
                pass
    except httpx.HTTPError:
        pass


async def _load_loop(side: str, n: int) -> None:
    """Keep `n` dummy requests in flight until the state flag is cleared."""
    state = _load_state[side]
    url = SIDES[side]
    active: set[asyncio.Task] = set()

    async with httpx.AsyncClient(timeout=httpx.Timeout(120.0, connect=10.0)) as client:
        while state["running"]:
            # Top up to n concurrent requests
            while len(active) < n and state["running"]:
                t = asyncio.create_task(_dummy_request(client, url))
                active.add(t)
                t.add_done_callback(active.discard)
            # Yield control so finished tasks can be reaped
            await asyncio.sleep(0.2)

    # Only cancel in-flight requests when stopping
    for t in list(active):
        if not t.done():
            t.cancel()
    active.clear()

    state["count"] = 0


@app.post("/load/<side>/start")
def load_start(side: str):
    if side not in SIDES:
        return jsonify({"error": "unknown side"}), 400
    body = request.get_json(force=True) or {}
    n = int(body.get("n", 8))
    n = max(1, min(n, 1024))

    state = _load_state[side]
    if state["running"]:
        return jsonify({"running": True, "count": state["count"]})

    state["running"] = True
    state["count"] = n

    def _runner():
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(_load_loop(side, n))
        finally:
            loop.close()

    import threading
    t = threading.Thread(target=_runner, daemon=True)
    t.start()
    state["task"] = t

    return jsonify({"running": True, "count": n})


@app.post("/load/<side>/stop")
def load_stop(side: str):
    if side not in SIDES:
        return jsonify({"error": "unknown side"}), 400
    state = _load_state[side]
    state["running"] = False
    state["count"] = 0
    return jsonify({"running": False, "count": 0})


@app.get("/load/<side>/status")
def load_status(side: str):
    if side not in SIDES:
        return jsonify({"error": "unknown side"}), 400
    state = _load_state[side]
    return jsonify({"running": state["running"], "count": state["count"]})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8080, debug=False)
