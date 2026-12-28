// Sends chat requests, renders streamed replies, and handles Stop.

"use strict";

const get = (id) => document.getElementById(id);
const composer = get("composer");
const promptInput = get("prompt");
const messages = get("messages");
const conversation = get("conversation");
const streamInput = get("stream");
const send = get("send");
const stop = get("stop");
const newChat = get("new-chat");
let config = null;
let online = false;
let current = null;
let history = [];

async function fetchJson(path, options) {
  const response = await fetch(path, options);
  if (!response.ok) throw new Error(await responseError(response));
  return response.json();
}

async function responseError(response) {
  const payload = await response.json().catch(() => null);
  if (typeof payload?.detail === "string") return payload.detail;
  if (Array.isArray(payload?.detail)) {
    return payload.detail.map((error) => error.msg).filter(Boolean).join("; ");
  }
  return `The server returned HTTP ${response.status}.`;
}

function setConnection(state) {
  online = state === "online";
  const indicator = get("connection");
  if (indicator.dataset.state !== state) {
    indicator.dataset.state = state;
    get("connection-label").textContent = online ? "Connected" : "Unavailable";
  }
  updateControls();
}

function updateControls() {
  send.disabled = !online || !config || Boolean(current) || !promptInput.value.trim();
  newChat.disabled = Boolean(current);
  get("settings").disabled = Boolean(current);
  streamInput.disabled = !config?.streaming || Boolean(current);
  stop.hidden = !current?.streaming;
  stop.disabled = !current?.requestId || current.cancelling;
  stop.textContent = current?.cancelling ? "Stopping…" : "Stop";
}

async function refreshServer() {
  try {
    const [nextConfig, metrics] = await Promise.all([
      fetchJson("/playground/config", { cache: "no-store" }),
      fetchJson("/v1/metrics", { cache: "no-store" }),
    ]);
    if (!current) {
      if (config?.streaming !== nextConfig.streaming) streamInput.checked = nextConfig.streaming;
      config = nextConfig;
      get("model-badge").textContent = config.model;
      get("backend").textContent = config.backend;
      get("device").textContent = config.device;
      get("mode-note").textContent = config.streaming
        ? "" : "Batched replies arrive when generation finishes.";
    }
    for (const state of ["queued", "running", "finished"]) {
      get(state).textContent = metrics.requests[state] ?? "—";
    }
    setConnection("online");
  } catch {
    for (const state of ["queued", "running", "finished"]) get(state).textContent = "—";
    setConnection("offline");
  }
}

function setFeedback(message) {
  get("feedback").textContent = message;
  get("feedback").hidden = !message;
}

function setStats({ elapsed, firstText, outputTokens } = {}) {
  get("elapsed").textContent = elapsed == null ? "—" : `${(elapsed / 1000).toFixed(2)} s`;
  get("first-text").textContent = firstText == null ? "—" : `${(firstText / 1000).toFixed(2)} s`;
  get("output-tokens").textContent = outputTokens ?? "—";
}

function addMessage(role, text) {
  const article = document.createElement("article");
  const title = document.createElement("h3");
  const body = document.createElement("p");
  const note = document.createElement("small");
  article.className = "message";
  article.dataset.role = role;
  title.textContent = role === "user" ? "You" : config.model;
  body.textContent = text;
  article.append(title, body, note);
  messages.append(article);
  return { body, note };
}

function scrollToLatest(force = false) {
  const remaining = conversation.scrollHeight - conversation.scrollTop - conversation.clientHeight;
  if (force || remaining < 100) conversation.scrollTop = conversation.scrollHeight;
}

async function readStream(response, onChunk) {
  if (!response.body) throw new Error("This browser could not read the response stream.");
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let lines = [];
  let done = false;
  try {
    while (!done) {
      const part = await reader.read();
      if (part.done) break;
      buffer += decoder.decode(part.value, { stream: true });
      let newline;
      while (!done && (newline = buffer.indexOf("\n")) !== -1) {
        const line = buffer.slice(0, newline).replace(/\r$/, "");
        buffer = buffer.slice(newline + 1);
        if (line.startsWith("data:")) lines.push(line.slice(5).replace(/^ /, ""));
        if (line === "" && lines.length) {
          const payload = lines.join("\n");
          lines = [];
          if (payload === "[DONE]") done = true;
          else onChunk(JSON.parse(payload));
        }
      }
    }
    if (!done) throw new Error("The stream ended before Inferix finished the response.");
  } finally {
    await reader.cancel().catch(() => {});
    reader.releaseLock();
  }
}

composer.addEventListener("submit", async (event) => {
  event.preventDefault();
  const prompt = promptInput.value.trim();
  if (!prompt || current || !config || !online || !composer.reportValidity()) return;
  const user = { role: "user", content: prompt };
  const streaming = config.streaming && streamInput.checked;
  current = { streaming, requestId: null, cancelling: false };
  promptInput.value = "";
  setFeedback("");
  setStats();
  get("welcome").hidden = true;
  addMessage("user", prompt);
  const answer = addMessage("assistant", "Waiting for the model…");
  answer.note.setAttribute("role", "status");
  scrollToLatest(true);
  updateControls();
  const start = performance.now();
  let firstText;
  let outputTokens;
  let text = "";
  let reason;
  try {
    const response = await fetch("/v1/chat/completions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        model: config.model,
        messages: [...history, user],
        max_tokens: get("max-tokens").valueAsNumber,
        temperature: get("temperature").valueAsNumber,
        top_p: get("top-p").valueAsNumber,
        stream: streaming,
      }),
    });
    if (!response.ok) throw new Error(await responseError(response));
    current.requestId = response.headers.get("X-Request-ID");
    updateControls();
    if (streaming) {
      await readStream(response, (chunk) => {
        if (chunk.error) throw new Error(chunk.error.message || "Generation failed.");
        const choice = chunk.choices?.[0];
        if (choice?.delta?.content) {
          firstText ??= performance.now() - start;
          text += choice.delta.content;
          answer.body.textContent = text;
          scrollToLatest();
        }
        if (choice?.finish_reason) reason = choice.finish_reason;
        if (chunk.usage) outputTokens = chunk.usage.completion_tokens;
      });
    } else {
      const payload = await response.json();
      text = payload.choices[0].message.content;
      reason = payload.choices[0].finish_reason;
      outputTokens = payload.usage?.completion_tokens;
    }
    answer.body.textContent = text || (reason === "cancelled" ? "Generation stopped." : "No text returned.");
    if (reason === "cancelled") answer.note.textContent = "Stopped";
    else if (reason === "length") answer.note.textContent = "Output token limit reached";
    else answer.note.textContent = "Complete";
    if (text && reason !== "cancelled") history.push(user, { role: "assistant", content: text });
    setStats({ elapsed: performance.now() - start, firstText, outputTokens });
  } catch (error) {
    answer.body.textContent = text || "Generation failed.";
    answer.note.textContent = "Response incomplete";
    setFeedback(error.message);
    if (!promptInput.value) promptInput.value = prompt;
  } finally {
    current = null;
    updateControls();
    scrollToLatest();
    void refreshServer();
  }
});

stop.addEventListener("click", async () => {
  const job = current;
  if (!job?.requestId || job.cancelling) return;
  job.cancelling = true;
  updateControls();
  try {
    await fetchJson(`/v1/requests/${encodeURIComponent(job.requestId)}/cancel`, { method: "POST" });
  } catch (error) {
    if (current === job) {
      setFeedback(error.message);
      job.cancelling = false;
      updateControls();
    }
  }
});

newChat.addEventListener("click", () => {
  if (current) return;
  history = [];
  messages.replaceChildren();
  get("welcome").hidden = false;
  promptInput.value = "";
  setFeedback("");
  setStats();
  updateControls();
  promptInput.focus();
});

promptInput.addEventListener("input", updateControls);
promptInput.addEventListener("keydown", (event) => {
  if (event.key !== "Enter" || event.shiftKey || event.isComposing) return;
  event.preventDefault();
  if (!send.disabled) composer.requestSubmit();
});

for (const example of document.querySelectorAll("[data-prompt]")) {
  example.addEventListener("click", () => {
    promptInput.value = example.dataset.prompt;
    updateControls();
    promptInput.focus();
  });
}

void refreshServer();
setInterval(() => {
  if (!document.hidden) void refreshServer();
}, 2500);
