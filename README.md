# vLLM base vs PR #66226 — EAGLE-3 TTFT Demo

A 3-container Docker Compose demo that visualizes the TTFT improvement from
[vLLM PR #66226](https://github.com/vllm-project/vllm/pull/66226)
(`num_speculative_tokens_under_prefill_load`) using EAGLE-3 speculative decoding.

## What it does

| Container | Role |
|---|---|
| `vllm_base` | vLLM **v0.34.0** serving `Qwen/Qwen3-8B` + EAGLE-3 (7 spec tokens), **no** PR flag. Port **8001**. |
| `vllm_pr` | vLLM **PR branch** serving the same model + EAGLE-3, **with** `num_speculative_tokens_under_prefill_load=4`. Port **8002**. |
| `webapp` | Flask + vanilla JS single-page app. Port **8080**. Left = base, right = PR. Live TTFT / TPOT / E2EL. |

Both vLLM engines share **one GPU** at ~46 % memory each. The web app can generate
dummy load (1-token prompts, 64-token outputs) on each side independently, and a
**"Send Both at the Same Time"** button fires a chat request to both engines concurrently
so you can compare TTFT side-by-side.

## Prerequisites

- Docker + Docker Compose v2
- NVIDIA GPU with NVIDIA Container Toolkit
- `~/.cache/huggingface` with model weights (or network access to download them)

## Build

```bash
# From this directory (watai_eot/)
docker compose build
```

This builds three images:
- `demo-vllm-base:latest` — from `vllm_base/` source
- `demo-vllm-pr:latest` — from `vllm_pr/` source
- `demo_webapp` — from `webapp/`

The vLLM images use the official `vllm/vllm-openai` base and pip-install the local
source with `VLLM_USE_PRECOMPILED=1` (no CUDA rebuild, since the PR is Python-only).

## Run

```bash
docker compose up -d
```

Wait for both vLLM servers to finish loading the model (check logs):

```bash
docker compose logs -f vllm_base vllm_pr
```

Look for `Application startup complete` in both. Then open:

**http://localhost:8080**

## Using the demo

1. **Start dummy load** on both sides (e.g. 8 concurrent requests each) using the
   ▶ Start Load buttons. This creates mixed prefill+decode load on each engine.
2. **Add ~8k context** on one or both sides using the 📄 +8k ctx button. This prepends
   a random ~8000-token story to the prompt.
3. Type a message and click **Send** (or **Send Both at the Same Time** for a
   simultaneous request to both engines).
4. Watch the metrics:
   - **TTFT** — time to first token (appears as soon as the first token streams in)
   - **TPOT** — time per output token (updates live as tokens print)
   - **E2EL** — end-to-end latency (appears when the stream finishes)
   - **Tokens** — number of output tokens received
5. **Clear** resets the chat and metrics for that side.

**Expected result:** Under dummy load, the PR side (`vllm_pr`) should show a **lower
TTFT** than the base side, because the PR shortens EAGLE-3 drafts from 7 to 4 on
prefill-heavy steps, allowing the long prefill to run alongside decodes in the same
scheduling step. Without load, the TTFTs should be similar.

## Stop

```bash
docker compose down
```

## Engine configuration (both sides)

| Parameter | Value |
|---|---|
| Model | `Qwen/Qwen3-8B` |
| Speculator | `RedHatAI/Qwen3-8B-speculator.eagle3` (EAGLE-3) |
| `num_speculative_tokens` | 7 |
| `num_speculative_tokens_under_prefill_load` | 4 (PR side only) |
| `enforce_eager` | true |
| `max_num_seqs` | 32 |
| `max_model_len` | 10240 |
| Prefix caching | disabled |
| `gpu_memory_utilization` | 0.46 |

## File layout

```
watai_eot/
├── docker-compose.yml          # 3 services, shared GPU, shared HF cache
├── Dockerfile.vllm             # Parameterized vLLM image (build arg SOURCE_DIR)
├── webapp/
│   ├── Dockerfile              # python:3.12-slim + Flask
│   ├── requirements.txt
│   ├── app.py                  # Flask: streaming proxy + dummy-load generator
│   ├── stories.py              # ~8k-token random story generator
│   ├── templates/
│   │   └── index.html          # Single-page UI
│   └── static/
│       ├── app.js              # Frontend logic (streaming, metrics, load)
│       └── style.css
├── vllm_base/                  # vLLM v0.34.0 source (no PR flag)
└── vllm_pr/                    # vLLM PR branch source (has PR flag)
```
