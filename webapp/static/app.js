/* vLLM speculative decoding demo — frontend logic */

const SIDES = ["base", "pr"];

// Per-side state
const state = {};
for (const s of SIDES) {
  state[s] = {
    ctxText: null,       // story text (16k), or null
    ctxSize: null,       // "16k"
    busy: false,         // request in flight
    messages: [],         // chat history for this side
    abort: null,          // AbortController for in-flight request
  };
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------
function $(id) { return document.getElementById(id); }

function fmtMs(ms) {
  if (ms == null) return "—";
  if (ms < 1000) return ms.toFixed(0) + " ms";
  return (ms / 1000).toFixed(2) + " s";
}

function addMsg(side, role, text) {
  const chat = $(`chat-${side}`);
  const div = document.createElement("div");
  div.className = `msg ${role}`;
  div.innerHTML = `<span class="role">${role === "user" ? "You" : "Assistant"}</span>`;
  const body = document.createElement("span");
  body.className = "msg-body";
  body.textContent = text;
  div.appendChild(body);
  chat.appendChild(div);
  chat.scrollTop = chat.scrollHeight;
  return body;
}

function setMetric(side, key, val, cls) {
  const el = $(`${key}-${side}`);
  el.textContent = val;
  el.className = "val" + (cls ? " " + cls : "");
}

function resetMetrics(side) {
  setMetric(side, "ttft", "—");
  setMetric(side, "tpot", "—");
  setMetric(side, "e2el", "—");
  setMetric(side, "tok", "0");
}

function resetPanel(side) {
  if (state[side].abort) {
    state[side].abort.abort();
    state[side].abort = null;
  }
  $(`chat-${side}`).innerHTML = "";
  resetMetrics(side);
  state[side].messages = [];
  state[side].ctxText = null;
  state[side].ctxSize = null;
  state[side].busy = false;
  $(`ctx-indicator-${side}`).classList.add("hidden");
  for (const sz of ["8", "16", "32"]) {
    $(`addCtx${sz}-${side}`).classList.remove("active");
    $(`addCtx${sz}-${side}`).textContent = `📄 +${sz}k ctx`;
  }
  $(`send-${side}`).disabled = false;
  $(`msg-${side}`).value = "";
}

// ---------------------------------------------------------------------------
// Send a chat request to one side (streaming)
// ---------------------------------------------------------------------------
async function sendRequest(side) {
  if (state[side].busy) return;
  state[side].busy = true;
  $(`send-${side}`).disabled = true;

  const userText = $(`msg-${side}`).value.trim();
  const maxTok = parseInt($(`maxTok-${side}`).value) || 1024;

  if (!userText && !state[side].ctxText) {
    state[side].busy = false;
    $(`send-${side}`).disabled = false;
    return;
  }

  // Build messages
  const messages = [];
  if (state[side].ctxText) {
    messages.push({ role: "system", content: state[side].ctxText });
  }
  if (userText) {
    messages.push({ role: "user", content: userText });
  }
  // Keep a minimal history
  state[side].messages.push(...messages);

  // Show user message in chat
  addMsg(side, "user", userText || "(16k context only)");
  if (state[side].ctxText) {
    const ctxPrev = document.createElement("div");
    ctxPrev.className = "ctx-preview";
    ctxPrev.textContent = `📄 [~${state[side].ctxSize} context attached: ${state[side].ctxText.slice(0, 80)}…]`;
    $(`chat-${side}`).appendChild(ctxPrev);
  }

  // Clear input
  $(`msg-${side}`).value = "";

  // Timing
  const t0 = performance.now();
  let firstTokenTime = null;
  let tokenCount = 0;
  let trueTokenCount = 0; // from server usage stats (true token count)
  let assistantBody = null;

  // Placeholder assistant message
  assistantBody = addMsg(side, "assistant", "…");

  state[side].abort = new AbortController();
  try {
    const resp = await fetch(`/chat/${side}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ messages, max_tokens: maxTok }),
      signal: state[side].abort.signal,
    });

    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);

    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    while (true) {
      if (!state[side].abort) break; // panel was reset
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      // Parse SSE lines
      const lines = buffer.split("\n");
      buffer = lines.pop(); // keep incomplete line in buffer

      for (const line of lines) {
        if (!line.startsWith("data: ")) continue;
        const data = line.slice(6).trim();
        if (data === "[DONE]") continue;
        try {
          const obj = JSON.parse(data);

          // Server-side error (e.g. vLLM unreachable, timeout)
          if (obj.error) {
            assistantBody.textContent = `(error: ${obj.error})`;
            continue;
          }

          // True token count from server usage stats (final chunk)
          if (obj.usage) {
            trueTokenCount = obj.usage.completion_tokens || 0;
            if (trueTokenCount > 0) {
              setMetric(side, "tok", String(trueTokenCount));
            }
            continue;
          }

          const text = obj.text || "";
          if (!text) continue;

          if (firstTokenTime === null) {
            firstTokenTime = performance.now();
            setMetric(side, "ttft", fmtMs(firstTokenTime - t0));
          }

          // Use server-side tokenizer count when available
          if (obj.tokens) {
            tokenCount = obj.tokens;
          } else {
            tokenCount++;
          }
          setMetric(side, "tok", String(tokenCount));

          // Update assistant message
          assistantBody.textContent = (assistantBody.textContent === "…" ? "" : assistantBody.textContent) + text;
          $(`chat-${side}`).scrollTop = $(`chat-${side}`).scrollHeight;

          // Live TPOT
          if (tokenCount > 1 && firstTokenTime) {
            const now = performance.now();
            const tpot = (now - firstTokenTime) / (tokenCount - 1);
            setMetric(side, "tpot", fmtMs(tpot));
          }
        } catch (_) { /* ignore parse errors */ }
      }
    }
  } catch (e) {
    if (e.name === "AbortError") return;
    assistantBody.textContent = `(error: ${e.message})`;
  }

  if (!state[side].busy) return; // panel was reset mid-stream

  const tEnd = performance.now();
  setMetric(side, "e2el", fmtMs(tEnd - t0));
  // Use true token count from usage stats when available (chunks batch multiple tokens)
  const finalTokCount = trueTokenCount > 0 ? trueTokenCount : tokenCount;
  if (finalTokCount > 1 && firstTokenTime) {
    const tpot = (tEnd - firstTokenTime) / (finalTokCount - 1);
    setMetric(side, "tpot", fmtMs(tpot));
  }

  state[side].busy = false;
  state[side].abort = null;
  $(`send-${side}`).disabled = false;
}

// ---------------------------------------------------------------------------
// Send both at the same time
// ---------------------------------------------------------------------------
function sendBoth() {
  // Enable both sends, fire simultaneously
  $(`send-base`).disabled = false;
  $(`send-pr`).disabled = false;
  sendRequest("base");
  sendRequest("pr");
}

// ---------------------------------------------------------------------------
// Add context (4k / 8k / 16k)
// ---------------------------------------------------------------------------
async function addContext(side, size) {
  const btn = $(`addCtx${size}-${side}`);
  btn.disabled = true;
  btn.textContent = "Loading…";
  try {
    const resp = await fetch(`/story/${size}k`);
    const data = await resp.json();
    if (data.error) throw new Error(data.error);
    state[side].ctxText = data.text;
    state[side].ctxSize = `${size}k`;
    $(`ctx-indicator-${side}`).classList.remove("hidden");
    $(`ctx-indicator-${side}`).textContent = `📄 ~${size}k context attached`;
    for (const sz of ["8", "16", "32"]) {
      const b = $(`addCtx${sz}-${side}`);
      b.classList.toggle("active", sz === String(size));
      b.textContent = sz === String(size) ? `📄 ${sz}k ✓` : `📄 +${sz}k ctx`;
    }
  } catch (e) {
    alert(`Failed to load story: ${e.message}`);
  }
  btn.disabled = false;
}

// ---------------------------------------------------------------------------
// Dummy load controls
// ---------------------------------------------------------------------------
async function toggleLoad(side, start) {
  let n = parseInt($(`loadN-${side}`).value) || 8;
  n = Math.max(1, Math.min(15, n));
  $(`loadN-${side}`).value = n;
  const url = `/load/${side}/${start ? "start" : "stop"}`;
  try {
    const resp = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: start ? JSON.stringify({ n }) : "{}",
    });
    const data = await resp.json();
    updateLoadStatus(side, data);
  } catch (e) {
    alert(`Load control error: ${e.message}`);
  }
}

function budgetText(side, count) {
  const BUDGET = 256;
  const SPEC = 15;
  if (side === "base") {
    const pct = (count * (SPEC + 1)) / BUDGET * 100;
    return `${pct.toFixed(1)}% budget used`;
  } else {
    const SPEC_PREFILL = 4;
    const lo = (count * (SPEC_PREFILL + 1)) / BUDGET * 100;
    const hi = (count * (SPEC + 1)) / BUDGET * 100;
    return `${lo.toFixed(1)}–${hi.toFixed(1)}% budget used`;
  }
}

function updateLoadStatus(side, data) {
  const statusEl = $(`loadStatus-${side}`);
  const startBtn = $(`loadStart-${side}`);
  const stopBtn = $(`loadStop-${side}`);
  if (data.running) {
    statusEl.textContent = `🔥 ${data.count} reqs running • ${budgetText(side, data.count)}`;
    statusEl.className = "load-status active";
    startBtn.disabled = true;
    stopBtn.disabled = false;
  } else {
    statusEl.textContent = "idle";
    statusEl.className = "load-status";
    startBtn.disabled = false;
    stopBtn.disabled = true;
  }
}

// ---------------------------------------------------------------------------
// Wire up event listeners
// ---------------------------------------------------------------------------
for (const side of SIDES) {
  // Send
  $(`send-${side}`).addEventListener("click", () => sendRequest(side));
  $(`msg-${side}`).addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      sendRequest(side);
    }
  });

  // Clear
  $(`clear-${side}`).addEventListener("click", () => resetPanel(side));

  // Add context (4k / 8k / 16k)
  for (const sz of ["8", "16", "32"]) {
    $(`addCtx${sz}-${side}`).addEventListener("click", () => addContext(side, sz));
  }

  // Load start/stop
  $(`loadStart-${side}`).addEventListener("click", () => toggleLoad(side, true));
  $(`loadStop-${side}`).addEventListener("click", () => toggleLoad(side, false));

}

// Send both
$("sendBothBtn").addEventListener("click", sendBoth);
