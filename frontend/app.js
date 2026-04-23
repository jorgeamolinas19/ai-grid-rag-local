const messages = document.querySelector("#messages");
const form = document.querySelector("#chatForm");
const input = document.querySelector("#queryInput");
const sourcesEl = document.querySelector("#sources");
const chunkBar = document.querySelector("#chunkBar");
const suggestionsEl = document.querySelector("#suggestions");
const statusEl = document.querySelector("#status");

const suggestions = [
  "What is the AT&T, Cisco, and NVIDIA AI Grid solution?",
  "How does it bring AI inference to the edge?",
  "What role does AT&T's IoT core play?",
  "What security model does the product use?",
  "What pilots and use cases were announced?"
];

let chunks = [];

function addMessage(role, text, extraClass = "") {
  const item = document.createElement("div");
  item.className = `message ${role} ${extraClass}`.trim();
  item.textContent = text;
  messages.appendChild(item);
  messages.scrollTop = messages.scrollHeight;
}

function renderSuggestions() {
  suggestionsEl.innerHTML = "";
  suggestions.forEach((question) => {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = question;
    button.addEventListener("click", () => {
      input.value = question;
      form.requestSubmit();
    });
    suggestionsEl.appendChild(button);
  });
}

function renderChunkBar(activeIds = []) {
  chunkBar.innerHTML = "";
  chunks.forEach((chunk) => {
    const pill = document.createElement("span");
    pill.className = `chunk-pill ${activeIds.includes(chunk.id) ? "active" : ""}`.trim();
    pill.textContent = chunk.label;
    chunkBar.appendChild(pill);
  });
}

function renderSources(sources = []) {
  if (!sources.length) {
    sourcesEl.className = "sources empty";
    sourcesEl.textContent = "No sources were retrieved.";
    renderChunkBar([]);
    return;
  }

  sourcesEl.className = "sources";
  sourcesEl.innerHTML = "";
  sources.forEach((source) => {
    const card = document.createElement("article");
    card.className = "source-card";
    card.innerHTML = `
      <strong>${escapeHtml(source.label)}</strong>
      <span class="score">Similarity ${Number(source.score).toFixed(3)}</span>
      <p>${escapeHtml(source.text)}</p>
    `;
    sourcesEl.appendChild(card);
  });
  renderChunkBar(sources.map((source) => source.id));
}

function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

async function loadChunks() {
  const response = await fetch("/api/chunks");
  const data = await response.json();
  chunks = data.chunks || [];
  renderChunkBar([]);
}

async function loadStatus() {
  const response = await fetch("/api/status");
  const data = await response.json();
  if (data.backend === "aws") {
    statusEl.textContent = data.paid_cloud_enabled ? "AWS enabled" : "AWS disabled";
    return;
  }
  statusEl.textContent = data.retrieval === "local-lsa-vector" ? "Free local vector" : "Free local mode";
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const query = input.value.trim();
  if (!query) return;

  input.value = "";
  addMessage("user", query);
  addMessage("assistant", "Thinking from the job description...");
  const pending = messages.lastElementChild;

  try {
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query, top_k: 3 })
    });
    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.error || "Request failed");
    }
    pending.textContent = data.answer;
    renderSources(data.sources || []);
  } catch (error) {
    pending.textContent = `Something went wrong: ${error.message}`;
    pending.classList.add("error");
  }
});

renderSuggestions();
loadStatus().catch(() => {
  statusEl.textContent = "Local mode";
});
loadChunks().catch((error) => {
  addMessage("assistant", `Could not load chunks: ${error.message}`, "error");
});
addMessage(
  "assistant",
  "Ask a question about the AI Grid product. I will answer only from the local source chunks and show the sections I used."
);
