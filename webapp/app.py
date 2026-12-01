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
from collections import deque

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
LOAD_POLL_INTERVAL_S = 0.02

# A short, meaningful prompt so the target model gets a real (if small)
# prefill and DFlash has something meaningful to draft against. Output length
# is drawn per request from [LOAD_MIN_OUT_TOKENS, LOAD_MAX_OUT_TOKENS].
_DUMMY_PROMPT = "What are the main advantages and disadvantages of remote work?"
LOAD_MIN_OUT_TOKENS = 1024
LOAD_MAX_OUT_TOKENS = 2048

# How far back (seconds) the live "current" metric reads (the big number).
DUMMY_METRIC_WINDOW_S = 5.0
# How far back (seconds) the per-second history for the trend chart reaches.
DUMMY_HISTORY_S = 60.0
DUMMY_HISTORY_STEP_S = 1.0

# Load-generator state per side. "stop" is the threading.Event of the current
# run (None if never started).
#   token_samples: (monotonic ts, n_tokens) entries, appended live as tokens
#     stream in, so throughput reflects in-progress generation, not just
#     finished requests.
#   acc_samples:   (monotonic ts, mean acceptance length) entries, appended
#     when a request completes (vLLM only reports acceptance in the final
#     usage chunk).
# Both are deques pruned to the last DUMMY_HISTORY_S seconds (the wider window
# feeds both the 5s live number and the 60s trend chart). All reads/writes go
# through _load_lock because gunicorn serves requests from multiple threads.
_load_state: dict[str, dict] = {
    s: {
        "running": False,
        "count": 0,
        "stop": None,
        "token_samples": deque(),
        "acc_samples": deque(),
    }
    for s in SIDES
}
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
def _record_dummy_tokens(side: str, n_tokens: int) -> None:
    """Record tokens that just streamed in, into the side's rolling history."""
    if n_tokens <= 0:
        return
    now = time.monotonic()
    cutoff = now - DUMMY_HISTORY_S
    with _load_lock:
        state = _load_state.get(side)
        if state is None:
            return
        dq = state["token_samples"]
        while dq and dq[0][0] < cutoff:
            dq.popleft()
        dq.append((now, n_tokens))


def _record_dummy_accept(side: str, accept_len: float, ts: float | None = None) -> None:
    """Record a per-chunk acceptance ratio into the rolling history.

    Called live on every streamed engine step (like _record_dummy_tokens) so the
    5s live window and the per-second chart track in-progress generation, not
    just finished requests. `ts` is the monotonic time the sample was taken.
    """
    if accept_len is None:
        return
    now = time.monotonic() if ts is None else ts
    cutoff = now - DUMMY_HISTORY_S
    with _load_lock:
        state = _load_state.get(side)
        if state is None:
            return
        dq = state["acc_samples"]
        while dq and dq[0][0] < cutoff:
            dq.popleft()
        dq.append((now, accept_len))


async def _dummy_request(side: str, client: httpx.AsyncClient, url: str) -> None:
    """Issue one dummy chat request, recording throughput and acceptance live.

    Sends a short, meaningful prompt and forces the output to a length drawn
    uniformly from [1024, 2048] tokens (min == max, so the request really runs
    that long rather than stopping early at EOS). Both metrics are recorded as
    the output streams in, so the rolling windows reflect in-progress
    generation, not just finished requests:
      - throughput: new tokens per streamed chunk (via the tokenizer).
      - acceptance: the running ratio tokens_so_far / steps_so_far, since each
        streamed engine step emits (1 + accepted_drafts) tokens. A base
        (no-spec-decode) request yields exactly 1.0 every step, so only ratios
        above 1.0 are recorded — this keeps the base side showing "—" while
        any spec-decode request that accepts a draft reports live.
    """
    max_tok = random.randint(LOAD_MIN_OUT_TOKENS, LOAD_MAX_OUT_TOKENS)
    payload = {
        "model": "Qwen/Qwen3-8B-FP8",
        "messages": [{"role": "user", "content": _DUMMY_PROMPT}],
        "max_tokens": max_tok,
        "min_tokens": max_tok,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    try:
        accumulated = ""
        prev_tokens = 0
        step_count = 0  # one engine step per streamed content chunk
        async with client.stream("POST", f"{url}/v1/chat/completions", json=payload) as resp:
            async for line in resp.aiter_lines():
                if not line.startswith("data: "):
                    continue
                chunk = line[6:]
                if chunk.strip() == "[DONE]":
                    break
                try:
                    data = json.loads(chunk)
                except json.JSONDecodeError:
                    continue
                # Live token count from the streamed delta (mirrors the /chat proxy).
                choices = data.get("choices") or []
                if choices:
                    text = (choices[0].get("delta") or {}).get("content", "")
                    if text:
                        step_count += 1  # each content chunk == one engine step
                        accumulated += text
                        if _tokenizer is not None:
                            cur = len(_tokenizer.encode(accumulated))
                        else:
                            cur = prev_tokens + 1
                        if cur > prev_tokens:
                            _record_dummy_tokens(side, cur - prev_tokens)
                            prev_tokens = cur
                            # Record the running acceptance ratio live (one
                            # sample per engine step) so the 5s window and the
                            # chart track in-progress generation.
                            #
                            # A base (no spec-decode) request emits exactly one
                            # token per step, so its ratio is always 1.0 — we
                            # skip those so the base side keeps showing "—".
                            # Any spec-decode request that accepts at least one
                            # draft pushes the ratio above 1.0, which is when
                            # we start recording.
                            if step_count > 0:
                                ratio = prev_tokens / step_count
                                if ratio > 1.0:
                                    _record_dummy_accept(side, ratio, time.monotonic())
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
                    t = asyncio.create_task(_dummy_request(side, client, url))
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
        state["token_samples"] = deque()
        state["acc_samples"] = deque()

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
        state["token_samples"] = deque()
        state["acc_samples"] = deque()
    return jsonify({"running": False, "count": 0})


def _build_history(token_samples, acc_samples, now):
    """Bin the retained samples into fixed 1s buckets aligned to the clock.

    Bucket boundaries come from the sample's own timestamp (ts // STEP), not
    from "how long ago" it was. This makes each 1-second window stable no
    matter when the status endpoint is polled, so every graphed point covers
    the same fixed window (consistent points).

    Returns (throughput_hist, acceptance_hist), each a list oldest→newest of
    length DUMMY_HISTORY_S // DUMMY_HISTORY_STEP_S. Throughput bins are
    tokens/s for that second; acceptance bins are the mean acceptance length
    recorded in that second (None when no request completed in it).

    The current, in-progress second is deliberately excluded: it isn't fully
    sampled yet, so including it would make the newest point jump up and down.
    The rightmost point is therefore the last *complete* second.
    """
    n = int(DUMMY_HISTORY_S // DUMMY_HISTORY_STEP_S)
    step = DUMMY_HISTORY_STEP_S
    # Exclude the current in-progress second so the newest point is stable.
    newest_bucket = int(now // step) - 1
    oldest_bucket = newest_bucket - (n - 1)

    tok = [0] * n
    acc_sum = [0] * n
    acc_cnt = [0] * n
    for ts, ntok in token_samples:
        b = int(ts // step)
        if oldest_bucket <= b <= newest_bucket:
            tok[b - oldest_bucket] += ntok
    for ts, alen in acc_samples:
        b = int(ts // step)
        if oldest_bucket <= b <= newest_bucket:
            acc_sum[b - oldest_bucket] += alen
            acc_cnt[b - oldest_bucket] += 1

    throughput_hist = [tok[i] / step for i in range(n)]
    acceptance_hist = [
        (acc_sum[i] / acc_cnt[i] if acc_cnt[i] else None) for i in range(n)
    ]
    return throughput_hist, acceptance_hist


@app.get("/load/<side>/status")
def load_status(side: str):
    if side not in SIDES:
        return jsonify({"error": "unknown side"}), 400
    with _load_lock:
        state = _load_state[side]
        running = state["running"]
        count = state["count"]
        token_samples = list(state["token_samples"])
        acc_samples = list(state["acc_samples"])

    now = time.monotonic()

    # Live "current" number: average over the short rolling window.
    cutoff = now - DUMMY_METRIC_WINDOW_S
    tok_window = [s for s in token_samples if s[0] >= cutoff]
    acc_window = [s for s in acc_samples if s[0] >= cutoff]
    throughput = (
        sum(s[1] for s in tok_window) / DUMMY_METRIC_WINDOW_S if tok_window else None
    )
    avg_accept = (
        sum(s[1] for s in acc_window) / len(acc_window) if acc_window else None
    )

    # Per-second history for the trend chart.
    throughput_hist, acceptance_hist = _build_history(token_samples, acc_samples, now)

    return jsonify(
        {
            "running": running,
            "count": count,
            "dummy": {
                "throughput_tps": throughput,
                "avg_acceptance_length": avg_accept,
                "window_s": DUMMY_METRIC_WINDOW_S,
                "samples": len(tok_window),
                "history": {
                    "span_s": DUMMY_HISTORY_S,
                    "step_s": DUMMY_HISTORY_STEP_S,
                    "throughput": throughput_hist,
                    "acceptance": acceptance_hist,
                },
            },
        }
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8080, debug=False)
