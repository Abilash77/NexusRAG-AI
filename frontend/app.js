const $ = (id) => document.getElementById(id);
const storage = {
  get(key, fallback) {
    try { return JSON.parse(localStorage.getItem(key)) ?? fallback; }
    catch { return fallback; }
  },
  set(key, value) {
    try { localStorage.setItem(key, JSON.stringify(value)); }
    catch { /* Keep the current workspace usable when storage is full. */ }
  },
};

const session = storage.get("nexus-session", crypto.randomUUID());
storage.set("nexus-session", session);
const chats = storage.get("nexus-chats", []);
const excluded = new Set(storage.get("nexus-excluded", []));
let active = null;
let busy = false;
let documents = [];
let retryTimer;

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text != null) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function persist() {
  storage.set("nexus-chats", chats.filter((chat) => chat.messages.length));
}

function togglePanel(panel, show) {
  $(panel).classList.toggle("open", show);
  $(panel === "history" ? "nav-toggle" : "library-toggle").setAttribute("aria-expanded", show);
}

function showEvidence(message) {
  $("route").textContent = message?.retrieval
    ? ({ vector: "Vector search", cross_ref: "Weaviate graph", graph_db: "Neo4j graph", RAG: "Vector search", dense: "Dense vector search", hybrid: "Hybrid search" }[message.retrieval] ?? message.retrieval)
    : "";
  const list = $("evidence");
  list.replaceChildren();
  const citations = message?.citations ?? [];
  if (!citations.length) list.append(element("p", "Retrieved evidence will appear here."));
  for (const citation of citations) {
    const details = element("details");
    details.id = "source-" + citation.id;
    const page = citation.page ? " · Page " + citation.page : "";
    details.append(element("summary", "[" + citation.id + "] " + citation.source + page));
    if (citation.chunk_id) details.append(element("small", "Chunk " + citation.chunk_id));
    if (citation.excerpt) details.append(element("p", citation.excerpt));
    list.append(details);
  }
}

function messageContent(message, container) {
  const parts = String(message.text ?? "").split(/(\[\d+\])/);
  for (const part of parts) {
    const id = Number(part.slice(1, -1));
    if (!message.citations?.some((citation) => citation.id === id)) {
      container.append(document.createTextNode(part));
      continue;
    }
    const button = element("button", part, "cite");
    button.addEventListener("click", () => {
      showEvidence(message);
      togglePanel("history", false);
      togglePanel("library", true);
      const detail = $("source-" + id);
      detail.open = true;
      detail.querySelector("summary").focus();
      detail.scrollIntoView({ block: "nearest" });
    });
    container.append(button);
  }
}

function renderChat() {
  const title = active?.title || "New conversation";
  $("thread-title").textContent = title;
  const nav = $("conversations");
  nav.replaceChildren();
  for (const chat of chats.filter((item) => item.messages.length)) {
    const button = element("button", chat.title);
    button.title = chat.title;
    button.setAttribute("aria-current", chat === active);
    button.addEventListener("click", () => {
      active = chat;
      togglePanel("history", false);
      renderChat();
    });
    nav.append(button);
  }
  const transcript = $("transcript");
  transcript.replaceChildren();
  if (!active?.messages.length) transcript.append($("welcome").content.cloneNode(true));
  for (const message of active?.messages ?? []) {
    const article = element("article", null, "message " + message.role);
    const content = element("div", null, "content");
    messageContent(message, content);
    article.append(element("strong", message.role === "user" ? "You" : "NexusRAG AI"), content);
    transcript.append(article);
  }
  transcript.scrollTop = transcript.scrollHeight;
  showEvidence(active?.messages.findLast((message) => message.role === "assistant"));
}

async function request(path, options = {}) {
  const response = await fetch("/api/v1" + path, {
    ...options, headers: { "X-Session-ID": session, ...options.headers },
  });
  if (!response.ok) {
    const data = await response.json().catch(() => ({}));
    throw new Error(typeof data.detail === "string" ? data.detail : "Request failed (" + response.status + ").");
  }
  return response;
}

function status(id, message, error = false) {
  $(id).textContent = message;
  $(id).classList.toggle("error", error);
}

async function loadDocuments() {
  clearTimeout(retryTimer);
  try {
    documents = await (await request("/files")).json();
    const sourceList = $("eval-sources");
    const selected = new Set(Array.from(sourceList.selectedOptions, option => option.value));
    sourceList.replaceChildren(...documents.filter(doc => doc.status === "indexed").map(doc => {
      const option = element("option", doc.name);
      option.value = doc.source_id;
      option.selected = selected.has(doc.source_id);
      return option;
    }));
    const list = $("documents");
    list.replaceChildren();
    if (!documents.length) list.append(element("p", "No documents uploaded yet."));
    for (const doc of documents) {
      const row = element("div", null, "document");
      const control = document.createElement("input");
      control.type = "checkbox";
      control.disabled = doc.status !== "indexed";
      control.checked = !control.disabled && !excluded.has(doc.source_id);
      control.addEventListener("change", () => {
        if (control.checked) excluded.delete(doc.source_id);
        else excluded.add(doc.source_id);
        storage.set("nexus-excluded", [...excluded]);
      });
      const label = element("label");
      label.append(control, document.createTextNode(doc.name));
      row.append(label, element("small", { indexing: "Indexing…", indexed: "Ready", failed: "Indexing failed", deleting: "Deletion pending" }[doc.status]));
      for (const warning of [doc.error, ...(doc.warnings ?? [])].filter(Boolean)) row.append(element("small", warning));
      row.append(element("small", "Version " + (doc.version ?? 1)));
      if (doc.status !== "indexing") {
        const actions = element("div", null, "document-actions");
        for (const [name, method, suffix] of [["Reindex","POST","/reindex"], ["Delete","DELETE",""]]) {
          if (name === "Reindex" && doc.status === "deleting") continue;
          const button = element("button", name);
          button.addEventListener("click", async () => {
            if (name === "Delete" && !window.confirm("Delete " + doc.name + " from the knowledge base?")) return;
            button.disabled = true;
            try { await request("/files/" + doc.id + suffix, { method }); }
            catch (error) { status("upload-status", error.message, true); }
            finally { await loadDocuments(); }
          });
          actions.append(button);
        }
        row.append(actions);
      }
      list.append(row);
    }
    if (documents.some((doc) => doc.status === "indexing")) retryTimer = setTimeout(loadDocuments, 1500);
  } catch (error) {
    status("upload-status", error.message, true);
    retryTimer = setTimeout(loadDocuments, 5000);
  }
}

async function consume(response, onEvent) {
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) throw new Error("The connection closed before the answer was complete.");
      buffer += value;
      let boundary;
      while ((boundary = buffer.indexOf("\n\n")) >= 0) {
        const frame = buffer.slice(0, boundary);
        buffer = buffer.slice(boundary + 2);
        if (frame.startsWith(":")) continue;
        const [event, data] = frame.split("\n");
        const type = event.slice(7);
        onEvent(type, JSON.parse(data.slice(6)));
        if (type === "answer") return;
      }
    }
  } finally {
    await reader.cancel().catch(() => {});
  }
}

$("composer").addEventListener("submit", async (event) => {
  event.preventDefault();
  const query = $("question").value.trim();
  if (!query || busy) return;
  const indexed = documents.filter((doc) => doc.status === "indexed");
  const sources = indexed.filter((doc) => !excluded.has(doc.source_id)).map((doc) => doc.source_id);
  if (indexed.length && !sources.length) {
    status("chat-status", "Select an indexed document in the knowledge base.", true);
    return;
  }
  if (!active) {
    active = { title: query.slice(0, 65), messages: [] };
    chats.unshift(active);
  }
  const thread = active;
  const message = { role: "assistant", text: "" };
  thread.messages.push({ role: "user", text: query }, message);
  $("question").value = "";
  $("send").disabled = busy = true;
  status("chat-status", "Searching for relevant evidence…");
  renderChat();
  try {
    const response = await request("/chat", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query, sources: indexed.length ? sources : null }),
    });
    await consume(response, (kind, value) => {
      if (kind === "error") throw new Error(value);
      if (kind === "token") {
        message.text += value;
        status("chat-status", "Generating answer…");
      } else if (kind === "answer") {
        Object.assign(message, { text: value.answer, citations: value.citations, retrieval: value.retrieval });
      }
      if (active === thread) renderChat();
    });
    status("chat-status", "");
  } catch (error) {
    message.text = error.message;
    status("chat-status", error.message, true);
  } finally {
    persist();
    $("send").disabled = busy = false;
    if (active === thread) renderChat();
  }
});

$("question").addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    $("composer").requestSubmit();
  }
});
$("file").addEventListener("change", async () => {
  const file = $("file").files[0];
  if (!file) return;
  const data = new FormData();
  data.append("file", file);
  $("file").disabled = true;
  status("upload-status", "Uploading…");
  try {
    await request("/upload/files", { method: "POST", body: data });
    status("upload-status", "");
    await loadDocuments();
  } catch (error) {
    status("upload-status", error.message, true);
  } finally {
    $("file").disabled = false;
    $("file").value = "";
  }
});
$("new").addEventListener("click", () => {
  active = null;
  togglePanel("history", false);
  renderChat();
  $("question").focus();
});
$("nav-toggle").addEventListener("click", () => {
  togglePanel("library", false);
  togglePanel("history", !$("history").classList.contains("open"));
});
$("library-toggle").addEventListener("click", () => {
  togglePanel("history", false);
  togglePanel("library", !$("library").classList.contains("open"));
});
$("about").addEventListener("click", () => $("about-dialog").showModal());

function theme(value) {
  document.documentElement.dataset.theme = value;
  $("theme").textContent = value === "dark" ? "☀" : "☾";
  $("theme").setAttribute("aria-label", "Switch to " + (value === "dark" ? "light" : "dark") + " theme");
}
theme(storage.get("nexus-theme", "dark"));
$("theme").addEventListener("click", () => {
  const value = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  theme(value);
  storage.set("nexus-theme", value);
});
renderChat();
loadDocuments();


$("evaluation").addEventListener("submit", async event => {
  event.preventDefault();
  const button = event.currentTarget.querySelector("button");
  button.disabled = true;
  status("eval-status", "Evaluating both retrieval modes?");
  try {
    const response = await request("/evaluate", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        query: $("eval-question").value, expected_answer: $("eval-answer").value,
        expected_sources: Array.from($("eval-sources").selectedOptions, option => option.value),
      }),
    });
    const output = $("eval-results");
    output.replaceChildren();
    for (const row of await response.json()) {
      const table = element("dl");
      output.append(element("h3", row.mode), table);
      for (const [label, value] of [
        ["Faithfulness", row.faithfulness], ["Answer overlap", row.answer_relevancy],
        ["Context precision", row.context_precision], ["Context recall", row.context_recall],
        ["Retrieval latency", row.retrieval_ms == null ? "Unavailable" : row.retrieval_ms + " ms"],
        ["Model tokens", row.token_usage.total_tokens ?? "Unavailable"],
      ]) table.append(element("dt", label), element("dd", value));
      output.append(element("p", row.answer));
    }
    status("eval-status", "");
  } catch (error) {
    status("eval-status", error.message, true);
  } finally {
    button.disabled = false;
  }
});
