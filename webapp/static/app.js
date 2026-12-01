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
    loadPoll: null,       // setInterval handle for dummy-load metrics polling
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
  // Note: dummy-load metrics are intentionally NOT reset here — they only clear
  // when the dummy load is stopped (see clearDummyMetrics / updateLoadStatus).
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

  // Clear the previous conversation so each send starts a fresh panel.
  // (The request itself is already independent; this only resets the visuals.)
  $(`chat-${side}`).innerHTML = "";
  state[side].messages = [];
  resetMetrics(side);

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

  // Show user message in chat (use the actual attached context size)
  addMsg(side, "user", userText || `(${state[side].ctxSize} context only)`);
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
    return `${Math.round(pct)}% budget used`;
  } else {
    const SPEC_PREFILL = 4;
    const lo = (count * (SPEC_PREFILL + 1)) / BUDGET * 100;
    const hi = (count * (SPEC + 1)) / BUDGET * 100;
    return `${Math.round(lo)}–${Math.round(hi)}% budget used`;
  }
}

// --- Dummy-load metrics (rolling window) -----------------------------
function fmtVal(v, digits = 2) {
  return v == null ? "—" : Number(v).toFixed(digits);
}

function fmtWindow(d) {
  // Show the rolling window size under the metric, e.g. "5 s window".
  if (d && d.window_s) {
    const w = Number(d.window_s);
    return `${Number.isInteger(w) ? w : w.toFixed(1)} s window`;
  }
  return "";
}

// Draw a live line chart of a per-second history onto a canvas. `data` is an
// array oldest→newest of numbers or null (null = no sample that second, e.g.
// no request finished → acceptance gap). `fixedMax` pins the y-axis top
// (values above it are clamped); omit for an auto-scaled axis. Redraws the
// full chart each call so the 500ms poll keeps it live.
function drawChart(canvas, data, unit, fixedMax) {
  if (!canvas) return;
  const dpr = window.devicePixelRatio || 1;
  const cssW = canvas.clientWidth || 0;
  const cssH = canvas.clientHeight || 0;
  if (cssW === 0 || cssH === 0) return; // tab hidden → no layout size yet
  if (canvas.width !== Math.round(cssW * dpr) || canvas.height !== Math.round(cssH * dpr)) {
    canvas.width = Math.round(cssW * dpr);
    canvas.height = Math.round(cssH * dpr);
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, cssW, cssH);

  const values = Array.isArray(data) ? data : [];
  const n = values.length;
  if (n === 0) {
    ctx.fillStyle = "#6b7280";
    ctx.font = "13px system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText("no data", cssW / 2, cssH / 2);
    return;
  }

  const padL = 42, padR = 8, padT = 10, padB = 20;
  const plotW = cssW - padL - padR;
  const plotH = cssH - padT - padB;

  const nums = values.filter((v) => v != null);
  let maxV = nums.length ? Math.max(...nums) : 0;
  if (fixedMax != null) {
    maxV = fixedMax; // pinned axis (e.g. 0–1000 tokens/s)
  } else {
    if (maxV <= 0) maxV = 1;
    maxV *= 1.12; // headroom above the line
  }

  const xAt = (i) => padL + (n <= 1 ? plotW / 2 : (plotW * i) / (n - 1));
  const yAt = (v) => padT + plotH - (plotH * Math.min(v, maxV)) / maxV;

  // Horizontal grid lines + y-axis labels.
  ctx.font = "10px system-ui, sans-serif";
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  const gridLines = 4;
  for (let g = 0; g <= gridLines; g++) {
    const val = (maxV * g) / gridLines;
    const y = yAt(val);
    ctx.strokeStyle = "rgba(255,255,255,0.08)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(cssW - padR, y);
    ctx.stroke();
    ctx.fillStyle = "#8b95a5";
    ctx.fillText(val >= 100 ? Math.round(val) : val.toFixed(1), padL - 6, y);
  }

  // Baseline (x axis).
  ctx.strokeStyle = "rgba(255,255,255,0.2)";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(padL, yAt(0));
  ctx.lineTo(cssW - padR, yAt(0));
  ctx.stroke();

  // X-axis time labels (seconds ago). The rightmost point is the last
  // *complete* second, so it sits ~1s in the past, not "now".
  ctx.fillStyle = "#8b95a5";
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  for (const ago of [60, 30, 1]) {
    const i = n - 1 - ago;
    if (i >= 0) {
      ctx.fillText(`-${ago}s`, xAt(i), cssH - padB + 5);
    }
  }

  // Build the line from the valid points, skipping nulls so the line stays
  // connected across seconds that had no sample.
  const pts = [];
  for (let i = 0; i < n; i++) {
    if (values[i] != null) pts.push([xAt(i), yAt(values[i])]);
  }

  // Fill under the line (light) then stroke the line itself.
  const stroke =
    getComputedStyle(canvas).getPropertyValue("--accent").trim() || "#5b8cff";
  if (pts.length) {
    ctx.beginPath();
    pts.forEach((p, idx) => (idx === 0 ? ctx.moveTo(p[0], p[1]) : ctx.lineTo(p[0], p[1])));
    ctx.lineTo(pts[pts.length - 1][0], yAt(0));
    ctx.lineTo(pts[0][0], yAt(0));
    ctx.closePath();
    ctx.fillStyle = stroke + "22"; // ~13% alpha
    ctx.fill();

    ctx.lineJoin = "round";
    ctx.lineCap = "round";
    ctx.beginPath();
    pts.forEach((p, idx) => (idx === 0 ? ctx.moveTo(p[0], p[1]) : ctx.lineTo(p[0], p[1])));
    ctx.strokeStyle = stroke;
    ctx.lineWidth = 2;
    ctx.stroke();

    // Emphasize the latest point.
    const [lx, ly] = pts[pts.length - 1];
    ctx.beginPath();
    ctx.arc(lx, ly, 3, 0, Math.PI * 2);
    ctx.fillStyle = stroke;
    ctx.fill();
  }

  // Unit label, top-left of the plot.
  ctx.fillStyle = "#8b95a5";
  ctx.font = "10px system-ui, sans-serif";
  ctx.textAlign = "left";
  ctx.textBaseline = "top";
  if (unit) ctx.fillText(unit, padL, 2);
}

function updateDummyMetrics(side, dummy, count) {
  const d = dummy || {};
  const tpsEl = $(`dummyTps-${side}`);
  const accEl = $(`dummyAcc-${side}`);
  const tpsSubEl = $(`dummyTpsSub-${side}`);
  const accSubEl = $(`dummyAccSub-${side}`);
  tpsEl.textContent = fmtVal(d.throughput_tps);
  accEl.textContent = fmtVal(d.avg_acceptance_length);
  const win = fmtWindow(d);
  const sub = win + (count > 0 ? (win ? " · " : "") + `${count} reqs running` : "");
  tpsSubEl.textContent = sub || "no data";
  accSubEl.textContent = sub || "no data";
  const hist = d.history || {};
  drawChart($(`dummyTpsChart-${side}`), hist.throughput, "tok/s", 1000);
  drawChart($(`dummyAccChart-${side}`), hist.acceptance, "tok/step");
}

async function pollLoadStatus(side) {
  try {
    const resp = await fetch(`/load/${side}/status`);
    const data = await resp.json();
    updateDummyMetrics(side, data.dummy, data.count);
  } catch (_) { /* ignore transient poll errors */ }
}

function startLoadPoll(side) {
  if (state[side].loadPoll) return; // already polling
  state[side].loadPoll = setInterval(() => pollLoadStatus(side), 500);
  pollLoadStatus(side); // refresh immediately
}

function stopLoadPoll(side) {
  if (state[side].loadPoll) {
    clearInterval(state[side].loadPoll);
    state[side].loadPoll = null;
  }
}

// Reset the dummy-metrics panes to idle. Called when the dummy load stops.
function clearDummyMetrics(side) {
  $(`dummyTps-${side}`).textContent = "—";
  $(`dummyAcc-${side}`).textContent = "—";
  $(`dummyTpsSub-${side}`).textContent = "no data";
  $(`dummyAccSub-${side}`).textContent = "no data";
  for (const c of [$(`dummyTpsChart-${side}`), $(`dummyAccChart-${side}`)]) {
    if (c) {
      const ctx = c.getContext("2d");
      if (ctx) ctx.clearRect(0, 0, c.width, c.height);
    }
  }
}

function updateLoadStatus(side, data) {
  const statusEl = $(`loadStatus-${side}`);
  const startBtn = $(`loadStart-${side}`);
  const stopBtn = $(`loadStop-${side}`);
  if (data.running) {
    statusEl.textContent = `${data.count} reqs running • ${budgetText(side, data.count)}`;
    statusEl.className = "load-status active";
    startBtn.disabled = true;
    stopBtn.disabled = false;
    startLoadPoll(side);
    if (data.dummy) updateDummyMetrics(side, data.dummy, data.count);
  } else {
    statusEl.textContent = "idle";
    statusEl.className = "load-status";
    startBtn.disabled = false;
    stopBtn.disabled = true;
    stopLoadPoll(side);
    clearDummyMetrics(side);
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

  // Tabs (chat / dummy throughput / avg acceptance)
  document.querySelectorAll(`.tab-btn[data-side="${side}"]`).forEach((btn) => {
    btn.addEventListener("click", () => {
      const tab = btn.dataset.tab;
      document.querySelectorAll(`.tab-btn[data-side="${side}"]`).forEach((b) =>
        b.classList.toggle("active", b === btn)
      );
      // Scope panes to this side's tab container (.panel-tabs)
      const container = btn.closest(".panel-tabs");
      container.querySelectorAll(".tab-pane").forEach((p) =>
        p.classList.toggle("active", p.dataset.pane === tab)
      );
    });
  });

}

// Send both
$("sendBothBtn").addEventListener("click", sendBoth);

// Advanced toggle: reveals the tab bar and the "Output tokens" control.
// Hidden by default (plain chat view); shown when toggled on.
const advancedToggle = $("advancedToggle");
if (advancedToggle) {
  advancedToggle.addEventListener("click", () => {
    const on = document.body.classList.toggle("advanced");
    advancedToggle.classList.toggle("on", on);
    advancedToggle.setAttribute("aria-checked", String(on));
  });
}
