const STORAGE_KEY = "research-agent-threads";

const STARTERS = [
  {
    label: "Chinook SQL",
    prompt: "How many tracks are in the Chinook database?",
  },
  {
    label: "Local docs",
    prompt: "According to the local notes, which FAISS index type is used and what similarity does it implement?",
  },
  {
    label: "Python HITL",
    prompt: "Use Python to compute the factorial of 10.",
  },
];

const state = {
  threadId: null,
  threads: loadStoredThreads(),
  abort: null,
  streaming: false,
  pendingHitl: null,
};

const els = {
  threadList: document.getElementById("thread-list"),
  transcript: document.getElementById("transcript"),
  prompt: document.getElementById("prompt"),
  composer: document.getElementById("composer"),
  sendBtn: document.getElementById("send-btn"),
  stopBtn: document.getElementById("stop-btn"),
  newThread: document.getElementById("new-thread"),
  runtimeMeta: document.getElementById("runtime-meta"),
  activeThread: document.getElementById("active-thread-label"),
  hitlCard: document.getElementById("hitl-card"),
  hitlPayload: document.getElementById("hitl-payload"),
  hitlApprove: document.getElementById("hitl-approve"),
  hitlReject: document.getElementById("hitl-reject"),
};

function loadStoredThreads() {
  try {
    return JSON.parse(localStorage.getItem(STORAGE_KEY) || "[]");
  } catch {
    return [];
  }
}

function saveThreads() {
  localStorage.setItem(STORAGE_KEY, JSON.stringify(state.threads));
}

function newId() {
  if (crypto.randomUUID) return crypto.randomUUID().replaceAll("-", "");
  return Math.random().toString(16).slice(2) + Date.now().toString(16);
}

function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function renderMarkdown(source) {
  const text = String(source || "");
  const fences = [];
  const withFences = text.replace(/```([\w-]*)\n?([\s\S]*?)```/g, (_, lang, code) => {
    const token = `@@FENCE${fences.length}@@`;
    fences.push(`<pre><code>${escapeHtml(code.replace(/\n$/, ""))}</code></pre>`);
    return token;
  });
  const escaped = escapeHtml(withFences)
    .replace(/`([^`]+)`/g, '<code class="inline-code">$1</code>')
    .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
    .replace(/\[([^\]]+)\]\((https?:[^)]+)\)/g, '<a href="$2" rel="noreferrer">$1</a>');
  const blocks = escaped.split(/\n{2,}/).map((block) => {
    if (block.startsWith("@@FENCE")) return block;
    if (/^[-*] /.test(block)) {
      const items = block
        .split("\n")
        .filter(Boolean)
        .map((line) => `<li>${line.replace(/^[-*] /, "")}</li>`)
        .join("");
      return `<ul>${items}</ul>`;
    }
    return `<p>${block.replaceAll("\n", "<br />")}</p>`;
  });
  return blocks.join("").replace(/@@FENCE(\d+)@@/g, (_, index) => fences[Number(index)]);
}

function readableArgs(name, args) {
  return ResearchDisplay.summarizeArgs(name, args);
}

function readableResult(name, content) {
  return ResearchDisplay.summarizeResult(name, content);
}

function setStreaming(active) {
  state.streaming = active;
  els.sendBtn.disabled = active || Boolean(state.pendingHitl);
  els.stopBtn.classList.toggle("hidden", !active);
  els.prompt.disabled = active || Boolean(state.pendingHitl);
}

function showHitl(payload) {
  state.pendingHitl = payload;
  const calls = payload.pending_tool_calls || [];
  els.hitlPayload.innerHTML = "";
  for (const call of calls) {
    const block = document.createElement("div");
    block.className = "hitl-call";
    const name = document.createElement("div");
    name.className = "tool-name";
    name.textContent = call.name || "tool";
    const body = document.createElement("pre");
    body.className = "tool-code";
    body.textContent = readableArgs(call.name, call.args);
    block.append(name, body);
    els.hitlPayload.appendChild(block);
  }
  els.hitlCard.classList.remove("hidden");
  setStreaming(false);
}

function hideHitl() {
  state.pendingHitl = null;
  els.hitlCard.classList.add("hidden");
  els.hitlPayload.innerHTML = "";
}

function upsertThread(threadId, title) {
  const existing = state.threads.find((item) => item.thread_id === threadId);
  if (existing) {
    if (title) existing.title = title;
    existing.updated_at = new Date().toISOString();
  } else {
    state.threads.unshift({
      thread_id: threadId,
      title: title || "Untitled thread",
      updated_at: new Date().toISOString(),
    });
  }
  state.threads.sort((a, b) => String(b.updated_at).localeCompare(String(a.updated_at)));
  saveThreads();
  renderThreads();
}

function renderThreads() {
  els.threadList.innerHTML = "";
  if (!state.threads.length) {
    const empty = document.createElement("div");
    empty.className = "status-line";
    empty.textContent = "No threads yet.";
    els.threadList.appendChild(empty);
    return;
  }
  for (const thread of state.threads) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "thread-item" + (thread.thread_id === state.threadId ? " active" : "");
    button.innerHTML = `<span class="thread-title">${escapeHtml(thread.title || "Untitled thread")}</span><span class="thread-id">${escapeHtml(thread.thread_id.slice(0, 12))}</span>`;
    button.addEventListener("click", () => openThread(thread.thread_id));
    els.threadList.appendChild(button);
  }
}

function renderEmpty() {
  els.transcript.innerHTML = `
    <div class="empty">
      <h1>Start a thread</h1>
      <p>Ask about the Chinook database, the local notes, or a sandboxed Python snippet. Tool calls show up inline. Sensitive Python runs wait for approval.</p>
      <div class="chips" id="starter-chips"></div>
    </div>
  `;
  const chips = document.getElementById("starter-chips");
  for (const starter of STARTERS) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "chip";
    button.textContent = starter.label;
    button.addEventListener("click", () => {
      els.prompt.value = starter.prompt;
      els.composer.requestSubmit();
    });
    chips.appendChild(button);
  }
}

function visibleAssistant(content) {
  return ResearchDisplay.displayAssistant(content);
}

function appendMessage(role, content) {
  const shown = role === "assistant" ? visibleAssistant(content) : content;
  if (role === "assistant" && !shown) return null;
  const article = document.createElement("article");
  article.className = `msg ${role}`;
  article.innerHTML = `<div class="msg-role">${role}</div><div class="msg-body">${renderMarkdown(shown)}</div>`;
  els.transcript.appendChild(article);
  els.transcript.scrollTop = els.transcript.scrollHeight;
  return article.querySelector(".msg-body");
}

function writeAssistant(body, content) {
  const shown = visibleAssistant(content);
  if (!shown) {
    if (body) body.closest(".msg")?.remove();
    return null;
  }
  if (!body) return appendMessage("assistant", shown);
  body.innerHTML = renderMarkdown(shown);
  els.transcript.scrollTop = els.transcript.scrollHeight;
  return body;
}

function appendStatus(text) {
  let line = els.transcript.querySelector(".status-line.live");
  if (!line) {
    line = document.createElement("div");
    line.className = "status-line live";
    els.transcript.appendChild(line);
  }
  line.textContent = text;
  els.transcript.scrollTop = els.transcript.scrollHeight;
}

function clearStatus() {
  els.transcript.querySelectorAll(".status-line.live").forEach((node) => node.remove());
}

function appendToolTrace(entry) {
  let details = els.transcript.querySelector("details.tool-trace.live");
  if (!details) {
    details = document.createElement("details");
    details.className = "tool-trace live";
    const summary = document.createElement("summary");
    summary.textContent = "Tool trace";
    details.appendChild(summary);
    els.transcript.appendChild(details);
  }
  const block = document.createElement("div");
  block.className = "tool-block";
  block.dataset.toolId = entry.id || "";
  const name = document.createElement("div");
  name.className = "tool-name";
  name.textContent = entry.name || "tool";
  const args = document.createElement("pre");
  args.className = "tool-code";
  args.textContent = readableArgs(entry.name, entry.args || {});
  block.append(name, args);
  details.appendChild(block);
  const summary = details.querySelector("summary");
  const names = [...details.querySelectorAll(".tool-name")].map((node) => node.textContent);
  summary.textContent = names.join(", ");
  els.transcript.scrollTop = els.transcript.scrollHeight;
  return block;
}

function finishToolTrace(name, content, toolCallId) {
  const details = els.transcript.querySelector("details.tool-trace.live");
  if (!details) return;
  const blocks = [...details.querySelectorAll(".tool-block")];
  const block =
    blocks.find((item) => toolCallId && item.dataset.toolId === toolCallId) ||
    [...blocks].reverse().find((item) => item.querySelector(".tool-name")?.textContent === name) ||
    blocks[blocks.length - 1];
  if (!block) return;
  const result = document.createElement("div");
  result.className = "tool-result";
  result.textContent = readableResult(name, content);
  block.appendChild(result);
}

function sealToolTrace() {
  els.transcript.querySelectorAll("details.tool-trace.live").forEach((node) => {
    node.classList.remove("live");
  });
}

function renderHistory(payload) {
  els.transcript.innerHTML = "";
  hideHitl();
  const messages = payload.messages || [];
  if (!messages.length) {
    renderEmpty();
    return;
  }
  let pendingTools = [];
  for (const message of messages) {
    if (message.type === "HumanMessage") {
      const text = String(message.content || "");
      if (text.startsWith("{") && text.includes("tool_retry")) continue;
      sealToolTrace();
      appendMessage("user", text);
    } else if (message.type === "AIMessage" && message.tool_calls && message.tool_calls.length) {
      pendingTools = message.tool_calls;
      for (const call of pendingTools) {
        appendToolTrace({ id: call.id, name: call.name, args: call.args });
      }
    } else if (message.type === "ToolMessage") {
      finishToolTrace(message.name, message.content, message.tool_call_id);
    } else if (message.type === "AIMessage" && message.content) {
      sealToolTrace();
      appendMessage("assistant", message.content);
    }
  }
  sealToolTrace();
  if (payload.interrupted) {
    showHitl(payload);
  }
}

async function readSse(response, handlers) {
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const parts = buffer.split("\n\n");
    buffer = parts.pop() || "";
    for (const part of parts) {
      const lines = part.split("\n");
      let event = "message";
      const dataLines = [];
      for (const line of lines) {
        if (line.startsWith("event:")) event = line.slice(6).trim();
        if (line.startsWith("data:")) dataLines.push(line.slice(5).trim());
      }
      if (!dataLines.length) continue;
      const data = JSON.parse(dataLines.join("\n"));
      if (handlers[event]) handlers[event](data);
    }
  }
}

async function streamRequest(url, body, title) {
  if (!state.threadId) state.threadId = newId();
  upsertThread(state.threadId, title);
  els.activeThread.textContent = state.threadId;
  hideHitl();
  setStreaming(true);
  state.abort = new AbortController();
  let assistantBody = null;
  let assistantText = "";

  try {
    const response = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
      signal: state.abort.signal,
    });
    if (!response.ok) {
      const detail = await response.text();
      throw new Error(detail || response.statusText);
    }
    await readSse(response, {
      step(data) {
        if (data.node && data.node !== "start") appendStatus(`step  ${data.node}`);
      },
      token(data) {
        clearStatus();
        assistantText += data.text || "";
        assistantBody = writeAssistant(assistantBody, assistantText);
      },
      tool_start(data) {
        clearStatus();
        assistantBody = null;
        assistantText = "";
        appendToolTrace(data);
      },
      tool_end(data) {
        finishToolTrace(data.name, data.content, data.tool_call_id || data.id);
      },
      interrupt(data) {
        clearStatus();
        sealToolTrace();
        showHitl(data);
      },
      done(data) {
        clearStatus();
        sealToolTrace();
        if (data.final_answer) assistantBody = writeAssistant(assistantBody, assistantText || data.final_answer);
      },
    });
  } catch (error) {
    if (error.name !== "AbortError") {
      clearStatus();
      appendMessage("assistant", `Request failed: ${error.message}`);
    } else {
      appendStatus("Stopped.");
    }
  } finally {
    state.abort = null;
    if (!state.pendingHitl) setStreaming(false);
    await refreshThreads();
  }
}

async function sendPrompt(text) {
  const message = text.trim();
  if (!message || state.streaming || state.pendingHitl) return;
  if (!state.threadId) {
    state.threadId = newId();
    els.transcript.innerHTML = "";
  }
  if (els.transcript.querySelector(".empty")) els.transcript.innerHTML = "";
  appendMessage("user", message);
  els.prompt.value = "";
  await streamRequest(
    "/chat",
    { message, thread_id: state.threadId, stream: true },
    message.slice(0, 72),
  );
}

async function resumeHitl(approved) {
  if (!state.threadId || !state.pendingHitl) return;
  hideHitl();
  await streamRequest(
    `/threads/${state.threadId}/resume`,
    { approved, stream: true, note: approved ? "" : "rejected from the web UI" },
  );
}

async function openThread(threadId) {
  if (state.streaming) return;
  state.threadId = threadId;
  els.activeThread.textContent = threadId;
  renderThreads();
  const response = await fetch(`/threads/${threadId}`);
  const payload = await response.json();
  renderHistory(payload);
  setStreaming(false);
}

async function refreshThreads() {
  try {
    const response = await fetch("/threads");
    const payload = await response.json();
    for (const thread of payload.threads || []) {
      upsertThread(thread.thread_id, thread.title);
    }
  } catch {
    renderThreads();
  }
}

async function loadConfig() {
  const response = await fetch("/config");
  const payload = await response.json();
  const hitl = payload.hitl_enabled ? "hitl on" : "hitl off";
  els.runtimeMeta.textContent = `${payload.provider} · ${payload.model} · ${hitl}`;
}

function startNewThread() {
  if (state.streaming) return;
  state.threadId = newId();
  hideHitl();
  els.activeThread.textContent = state.threadId;
  renderEmpty();
  renderThreads();
  setStreaming(false);
  els.prompt.focus();
}

els.composer.addEventListener("submit", (event) => {
  event.preventDefault();
  sendPrompt(els.prompt.value);
});

els.prompt.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    els.composer.requestSubmit();
  }
});

els.stopBtn.addEventListener("click", () => {
  if (state.abort) state.abort.abort();
});

els.newThread.addEventListener("click", startNewThread);
els.hitlApprove.addEventListener("click", () => resumeHitl(true));
els.hitlReject.addEventListener("click", () => resumeHitl(false));

renderThreads();
renderEmpty();
loadConfig();
refreshThreads();
