"use strict";

const $ = (selector) => document.querySelector(selector);
const TOKEN = "tactivision-analyst-token";

// All text, including the model's, is inserted as text nodes, never as HTML.
function el(tag, props = {}, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
}

// sessionStorage: the token is forgotten when the tab closes.
const token = () => {
  try { return sessionStorage.getItem(TOKEN) || ""; } catch { return ""; }
};

let history = [];
let conversation = 0;

function turn(who, text, className = "") {
  const node = el("div", { className: "turn" },
    el("p", { className: "who" }, who),
    el("p", { className: `body ${className}` }, text));
  $("#log").append(node);
  return node;
}

function sourceDetails(source) {
  const name = `${source.tool} ${source.arguments ? JSON.stringify(source.arguments) : ""}`;
  if (source.error) return el("details", {}, el("summary", {}, `${name}: failed`), el("p", {}, source.error));
  const sample = Array.isArray(source.sample_size) ? source.sample_size.join(" | ") : source.sample_size;
  return el("details", {},
    el("summary", {}, `Source: ${name}`),
    el("p", {}, source.source),
    el("p", {}, `Sample: ${sample}`),
    el("ul", {}, ...source.limitations.map((l) => el("li", {}, l))),
    el("pre", {}, JSON.stringify(source.data, null, 1)));
}

async function ask(question) {
  const started = conversation;
  turn("You", question);
  const pending = turn("Analyst", "Looking up the data…");
  const body = pending.querySelector(".body");
  try {
    const response = await fetch("/api/analyst/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json", Authorization: `Bearer ${token()}` },
      body: JSON.stringify({ question, history }),
    });
    const reply = await response.json().catch(() => ({}));
    if (!response.ok) {
      const retry = response.headers.get("Retry-After");
      throw new Error((typeof reply.detail === "string" ? reply.detail : `Request failed (${response.status})`)
        + (retry ? ` Try again in ${retry} s.` : ""));
    }
    if (started !== conversation) return;
    body.textContent = reply.answer;
    if (!reply.used_data) pending.append(el("p", { className: "who" }, "No data was looked up for this answer."));
    pending.append(...reply.sources.map(sourceDetails),
      el("p", { className: "who" }, `${reply.model} · ${reply.usage.tokens} tokens`));
    if (reply.figures_verified) {
      history = [...history, { role: "user", text: question },
        { role: "assistant", text: reply.answer.slice(0, 4000) }].slice(-8);
    }
  } catch (error) {
    body.textContent = error.message;
    body.classList.add("error");
  }
}

$("#access").addEventListener("submit", (event) => {
  event.preventDefault();
  try {
    sessionStorage.setItem(TOKEN, new FormData(event.target).get("token").trim());
    event.target.reset();
    $("#accessState").textContent = "Token saved for this tab.";
  } catch {
    $("#accessState").textContent = "This browser blocks storage, so the token cannot be kept.";
  }
});

$("#ask").addEventListener("submit", async (event) => {
  event.preventDefault();
  const field = event.target.elements.question;
  const question = field.value.trim();
  if (!question) return;
  if (!token()) {
    $("#accessState").textContent = "Enter the access token first.";
    return;
  }
  const button = event.target.querySelector("button[type=submit]");
  button.disabled = true;
  field.value = "";
  await ask(question);
  button.disabled = false;
});

$("#clear").addEventListener("click", () => {
  conversation += 1;
  history = [];
  $("#log").replaceChildren();
});

(async function init() {
  if (token()) $("#accessState").textContent = "Token saved for this tab.";
  try {
    const status = await (await fetch("/api/analyst/status")).json();
    $("#status").textContent = status.enabled ? "Ready." : `Not available: ${status.detail}`;
  } catch {
    $("#status").textContent = "The server cannot be reached.";
  }
})();
