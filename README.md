# vLLM base vs PR #66226 — EAGLE-3 TTFT Demo

A 3-container Docker Compose demo that visualizes the TTFT improvement from [vLLM PR #66226](https://github.com/vllm-project/vllm/pull/66226) (`num_speculative_tokens_under_prefill_load`) using DFlash speculative decoding.

![Demo](demo.gif)

## Prerequisites

- Docker + Docker Compose v2
- NVIDIA GPU with NVIDIA Container Toolkit

## Run

```bash
docker compose up -d
```

**http://localhost:8080**

## Using the demo

1. **Start dummy load** on both sides (e.g. 15 concurrent requests each) using the "Start Load buttons". This creates a decode load on each engine.
2. **Add ~16k context** on one or both sides using the 📄 +16k ctx button. This prepends a ~16000-token story to the prompt.
3. Type a message and click **Send** (or **Send Both at the Same Time** for a simultaneous request to both engines).
4. Watch the metrics:
   - **TTFT** — time to first token (appears as soon as the first token streams in)
   - **TPOT** — time per output token (updates live as tokens print)
   - **E2EL** — end-to-end latency (appears when the stream finishes)
   - **Tokens** — number of output tokens received
5. **Clear** resets the chat and metrics for that side.

**Expected result:** Under dummy load, the PR side (`vllm_pr`) should show a **lower
TTFT** than the base side, because the PR shortens DFlash drafts from 15 to 4 on
prefill-heavy steps, allowing the long prefill to run alongside decodes in the same
scheduling step. Without load, the TTFTs should be similar.

## Stop

```bash
docker compose down
```
