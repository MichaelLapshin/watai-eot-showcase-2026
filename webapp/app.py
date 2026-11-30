"""Flask backend for the vLLM base-vs-PR DFlash demo.

Routes:
  GET  /                         -> index.html
  GET  /healthz                  -> liveness probe used by docker compose
  GET  /story/<size>             -> JSON {text}  (fixed story, 8k or 16k, static file)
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
import random
import threading
import time
import uuid

import httpx
from flask import Flask, Response, jsonify, render_template, request, stream_with_context

app = Flask(__name__, static_folder="static", static_url_path="", template_folder="templates")

# Qwen3 tokenizer for accurate live token counting. If it can't be loaded
# (no network and not in the HF cache), the app still starts and the frontend
# falls back to counting streamed chunks.
import logging

from transformers import AutoTokenizer

_log = logging.getLogger("demo")
try:
    _tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B-FP8")
except Exception as _e:  # noqa: BLE001
    _tokenizer = None
    _log.warning("Tokenizer unavailable, live token counts will be approximate: %s", _e)

# Fixed context stories (static files, generated once with a fixed seed)
_STORY_DIR = os.path.dirname(__file__)
_STORIES = {}
for _size in ("8k", "16k", "32k"):
    with open(os.path.join(_STORY_DIR, f"story_{_size}.txt"), encoding="utf-8") as _f:
        _STORIES[_size] = _f.read()

SIDES = {
    "base": os.environ.get("VLLM_BASE_URL", "http://vllm_base:8001"),
    "pr": os.environ.get("VLLM_PR_URL", "http://vllm_pr:8002"),
}

# Dummy-load request shape and how often finished requests are replaced.
LOAD_MIN_TOKENS = 1024
LOAD_MAX_TOKENS = 4096
LOAD_POLL_INTERVAL_S = 0.02

# Load-generator state per side. "stop" is the threading.Event of the current
# run (None if never started). All reads/writes of start/stop go through
# _load_lock because gunicorn serves requests from multiple threads.
_load_state: dict[str, dict] = {s: {"running": False, "count": 0, "stop": None} for s in SIDES}
_load_lock = threading.Lock()


# ---------------------------------------------------------------------------
# Static / page
# ---------------------------------------------------------------------------
@app.get("/")
def index():
    return render_template("index.html")


@app.get("/healthz")
def healthz():
    return jsonify({"status": "ok"})


@app.get("/story/<size>")
def get_story(size: str):
    if size not in _STORIES:
        return jsonify({"error": f"unknown size '{size}', expected 4k, 8k or 16k"}), 400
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
                                    out = {"text": text}
                                    if _tokenizer is not None:
                                        accumulated += text
                                        out["tokens"] = len(_tokenizer.encode(accumulated))
                                    yield f"data: {json.dumps(out)}\n\n"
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
    """Issue one dummy chat request: short prompt, random fixed output length.

    The length is drawn per request so the in-flight requests finish at
    different times; with a fixed length they would finish and refill in waves,
    and the number of running decodes would swing around the target.
    """
    num_tokens = random.randint(LOAD_MIN_TOKENS, LOAD_MAX_TOKENS)
    payload = {
        "model": "Qwen/Qwen3-8B-FP8",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": num_tokens,
        "min_tokens": num_tokens,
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


async def _load_loop(side: str, n: int, stop: threading.Event) -> None:
    """Keep `n` dummy requests in flight until `stop` is set.

    Each run owns its own `stop` event. Stopping and immediately restarting
    therefore can't revive the old loop: the old loop sees its own event set
    and exits, while the new loop watches a fresh event.
    """
    url = SIDES[side]
    active: set[asyncio.Task] = set()

    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(120.0, connect=10.0)) as client:
            while not stop.is_set():
                # Top up to n concurrent requests
                while len(active) < n and not stop.is_set():
                    t = asyncio.create_task(_dummy_request(client, url))
                    active.add(t)
                    t.add_done_callback(active.discard)
                # Yield control so finished tasks can be reaped and replaced
                await asyncio.sleep(LOAD_POLL_INTERVAL_S)
    finally:
        # Only cancel in-flight requests when stopping; wait for the
        # cancellations so the upstream connections are really closed.
        pending = list(active)
        for t in pending:
            t.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)


@app.post("/load/<side>/start")
def load_start(side: str):
    if side not in SIDES:
        return jsonify({"error": "unknown side"}), 400
    body = request.get_json(force=True) or {}
    n = int(body.get("n", 8))
    n = max(1, min(n, 1024))

    with _load_lock:
        state = _load_state[side]
        if state["running"]:
            return jsonify({"running": True, "count": state["count"]})

        stop = threading.Event()
        state["running"] = True
        state["count"] = n
        state["stop"] = stop

        def _runner():
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            try:
                loop.run_until_complete(_load_loop(side, n, stop))
            except Exception:  # noqa: BLE001
                _log.exception("load generator for %s crashed", side)
            finally:
                loop.close()
                # Only clear state if this run is still the current one.
                with _load_lock:
                    if state["stop"] is stop:
                        state["running"] = False
                        state["count"] = 0

        threading.Thread(target=_runner, daemon=True).start()

    return jsonify({"running": True, "count": n})


@app.post("/load/<side>/stop")
def load_stop(side: str):
    if side not in SIDES:
        return jsonify({"error": "unknown side"}), 400
    with _load_lock:
        state = _load_state[side]
        if state["stop"] is not None:
            state["stop"].set()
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
