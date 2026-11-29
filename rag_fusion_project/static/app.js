"use strict";

/* =========================================================
   RAG Fusion Studio — controller & state (vanilla JS, no deps)
   Rendering functions live in render.js (loaded before this file).
   ========================================================= */

const $ = (sel) => document.querySelector(sel);

/* ---------- text helpers (shared with render.js) ---------- */
function esc(s) {
  return String(s == null ? "" : s)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function titleOf(doc) {
  const m = doc && doc.metadata ? doc.metadata : {};
  return m.title || (doc && doc.doc_id) || "Untitled";
}

function shorten(s, n = 40) {
  s = String(s || "");
  return s.length > n ? s.slice(0, n - 1) + "…" : s;
}

function truncate(s, n = 220) {
  s = String(s || "");
  return s.length > n ? s.slice(0, n - 1) + "…" : s;
}

/* ---------- API ---------- */
async function api(path, opts) {
  const res = await fetch(path, opts);
  let data = null;
  try { data = await res.json(); } catch (_) { /* non-JSON */ }
  if (!res.ok) {
    const d = data && (data.detail || data.message);
    const msg = typeof d === "string" ? d : (d ? JSON.stringify(d) : "Request failed (" + res.status + ")");
    const err = new Error(msg);
    err.status = res.status;
    throw err;
  }
  return data;
}

/* ---------- toast ---------- */
let toastTimer = null;
function toast(msg, type) {
  const el = $("#toast");
  el.textContent = msg;
  el.className = "toast" + (type === "error" ? " is-error" : type === "success" ? " is-success" : "");
  el.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { el.hidden = true; }, 4200);
}

/* ---------- config / payload ---------- */
function currentMode() {
  return document.querySelector(".seg-btn.is-active").dataset.mode;
}

function buildPayload() {
  const query = $("#query-input").value.trim();
  if (!query) return null;
  const payload = {
    query: query,
    num_queries: parseInt($("#num-queries").value, 10) || 4,
    top_k: parseInt($("#top-k").value, 10) || 3,
    mode: currentMode()
  };
  if (payload.mode === "ollama") {
    payload.ollama_url = currentOllamaHost();
    const sel = $("#ollama-model-select");
    payload.ollama_model = (!sel.hidden && sel.value) ? sel.value : ($("#ollama-model-manual").value.trim() || "llama3.2");
  } else if (payload.mode === "openai") {
    payload.openai_api_key = $("#openai-key").value.trim();
    payload.openai_model = $("#openai-model").value.trim() || "gpt-4o-mini";
  }
  return payload;
}

function currentOllamaHost() {
  const sel = $("#ollama-host").value;
  if (sel === "__custom__") return $("#ollama-host-custom").value.trim() || "http://localhost:11434";
  return sel;
}

function onOllamaHostChange() {
  const sel = $("#ollama-host");
  const custom = $("#ollama-host-custom");
  if (sel.value === "__custom__") {
    custom.hidden = false;
    custom.focus();
  } else {
    custom.hidden = true;
    loadOllamaModels(sel.value);
  }
}

async function loadOllamaModels(host) {
  const select = $("#ollama-model-select");
  const manual = $("#ollama-model-manual");
  const status = $("#ollama-model-status");
  status.textContent = "Loading available models…";
  select.disabled = true;
  try {
    const data = await api("/api/ollama/models?host=" + encodeURIComponent(host));
    const models = (data.models || []).filter(Boolean);
    if (!models.length) throw new Error("No models found");
    select.innerHTML = models.map((m) => '<option value="' + esc(m) + '">' + esc(m) + '</option>').join("");
    select.hidden = false;
    manual.hidden = true;
    status.textContent = models.length + " model(s) available";
  } catch (err) {
    select.hidden = true;
    manual.hidden = false;
    if (!manual.value) manual.value = "llama3.2";
    if (err && err.status === 404) {
      status.textContent = "Model list endpoint missing (404) — the server may be running an older version. Restart it (double-click run_demo.bat), or enter a model name manually.";
    } else if (err && err.status === 502) {
      status.textContent = "Ollama service unreachable at " + host + " — enter a model name manually.";
    } else {
      status.textContent = "Could not load models — enter a model name manually.";
    }
  } finally {
    select.disabled = false;
  }
}

/* ---------- run actions ---------- */
function setRunning(running, label) {
  $("#run-query").disabled = running;
  $("#run-compare").disabled = running;
  if (running) $("#results").innerHTML = loadingMarkup(label);
}

async function runQuery() {
  const payload = buildPayload();
  if (!payload) { toast("Enter a query first.", "error"); return; }
  setRunning(true, "Running RAG-Fusion pipeline…");
  try {
    const data = await api("/api/rag/query", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    });
    renderFusion(data);
  } catch (e) {
    showError(e.message || "Something went wrong.");
  } finally {
    setRunning(false);
  }
}

async function runCompare() {
  const payload = buildPayload();
  if (!payload) { toast("Enter a query first.", "error"); return; }
  setRunning(true, "Running full comparison…");
  try {
    const data = await api("/api/rag/compare", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    });
    renderCompare(data);
  } catch (e) {
    showError(e.message || "Something went wrong.");
  } finally {
    setRunning(false);
  }
}

/* ---------- knowledge base ---------- */
async function loadHealth() {
  const pill = $("#health-pill");
  try {
    const h = await api("/health");
    pill.dataset.state = "healthy";
    $("#health-label").textContent = "Healthy";
    $("#doc-count-chip").textContent = h.total_indexed_documents + " docs";
    $("#k-chip").textContent = "k=" + h.rrf_smoothing_constant_k;
  } catch (_) {
    pill.dataset.state = "error";
    $("#health-label").textContent = "Offline";
  }
}

async function loadDocuments() {
  const list = $("#doc-list");
  try {
    const d = await api("/api/documents");
    const docs = d.documents || [];
    $("#kb-count").textContent = docs.length + " documents";
    if (!docs.length) {
      list.innerHTML = '<div class="empty-state">No documents indexed. Add one below, or reset to samples.</div>';
      return;
    }
    list.innerHTML = docs.map((doc) => {
      const m = doc.metadata || {};
      return '<div class="doc-item">' +
        '<div class="doc-item-head">' +
          '<p class="doc-item-title" title="' + esc(titleOf(doc)) + '">' + esc(titleOf(doc)) + '</p>' +
          '<span class="badge badge-info mono">' + esc(doc.doc_id) + '</span>' +
        '</div>' +
        (m.category ? '<span class="badge">' + esc(m.category) + '</span>' : '') +
      '</div>';
    }).join("");
  } catch (_) {
    list.innerHTML = '<div class="empty-state">Could not load documents.</div>';
  }
}

async function addDocument(e) {
  e.preventDefault();
  const docId = $("#doc-id").value.trim();
  const text = $("#doc-text").value.trim();
  if (!docId || !text) { toast("Doc ID and content are required.", "error"); return; }

  const payload = {
    doc_id: docId,
    text: text,
    title: $("#doc-title").value.trim() || null,
    category: $("#doc-category").value.trim() || null,
    metadata: {}
  };
  const source = $("#doc-source").value.trim();
  if (source) payload.metadata.source = source;

  const btn = e.target.querySelector("button[type=submit]");
  btn.disabled = true;
  try {
    const res = await api("/api/documents", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    });
    toast(res.message || "Document added.", "success");
    e.target.reset();
    await Promise.all([loadDocuments(), loadHealth()]);
  } catch (err) {
    toast(err.message || "Failed to add document.", "error");
  } finally {
    btn.disabled = false;
  }
}

async function resetData() {
  const btn = $("#reset-btn");
  btn.disabled = true;
  try {
    const res = await api("/api/reset-data", { method: "POST" });
    toast(res.message || "Reset complete.", "success");
    await Promise.all([loadDocuments(), loadHealth()]);
  } catch (err) {
    toast(err.message || "Reset failed.", "error");
  } finally {
    btn.disabled = false;
  }
}

/* ---------- file import ---------- */
let stagedFiles = [];

function formatSize(bytes) {
  if (bytes < 1024) return bytes + " B";
  if (bytes < 1048576) return (bytes / 1024).toFixed(1) + " KB";
  return (bytes / 1048576).toFixed(1) + " MB";
}

function stageFiles(fileList) {
  for (const f of fileList) stagedFiles.push(f);
  renderStagedFiles();
}

function renderStagedFiles() {
  const el = $("#staged-files");
  const btn = $("#btn-import");
  if (!stagedFiles.length) {
    el.hidden = true;
    el.innerHTML = "";
    btn.disabled = true;
    return;
  }
  el.hidden = false;
  el.innerHTML = stagedFiles.map((f, i) =>
    '<div class="doc-item">' +
      '<div class="doc-item-head">' +
        '<p class="doc-item-title" title="' + esc(f.name) + '">' + esc(f.name) + '</p>' +
        '<button type="button" class="remove-file" data-i="' + i + '" aria-label="Remove ' + esc(f.name) + '">×</button>' +
      '</div>' +
      '<span class="badge">' + esc(formatSize(f.size)) + '</span>' +
    '</div>'
  ).join("");
  btn.disabled = false;
  el.querySelectorAll(".remove-file").forEach((b) => {
    b.addEventListener("click", () => {
      stagedFiles.splice(parseInt(b.dataset.i, 10), 1);
      renderStagedFiles();
    });
  });
}

async function importFiles() {
  if (!stagedFiles.length) return;
  const btn = $("#btn-import");
  btn.disabled = true;
  btn.textContent = "Importing…";
  const files = [];
  for (const f of stagedFiles) {
    try {
      files.push({ filename: f.name, content: await f.text() });
    } catch (_) {
      files.push({ filename: f.name, content: "" });
    }
  }
  try {
    const res = await api("/api/documents/import", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ files: files })
    });
    renderImportFeedback(res);
    toast(res.message || "Import complete.", "success");
    stagedFiles = [];
    renderStagedFiles();
    await Promise.all([loadDocuments(), loadHealth()]);
  } catch (err) {
    toast(err.message || "Import failed.", "error");
  } finally {
    btn.disabled = false;
    btn.textContent = "Import documents";
  }
}

function renderImportFeedback(res) {
  const el = $("#import-feedback");
  const results = (res && res.results) || [];
  el.innerHTML = results.map((r) => {
    if (r.error) {
      return '<div class="error-block"><span class="err-icon" aria-hidden="true">!</span><div><strong>' + esc(r.filename) + '</strong><br>' + esc(r.error) + '</div></div>';
    }
    return '<p class="hint">' + esc(r.filename) + ' → ' + r.documents_added + ' document(s): ' + (r.doc_ids || []).map((id) => esc(id)).join(", ") + '</p>';
  }).join("");
}

/* ---------- bindings ---------- */
function bindNumQueries() {
  const s = $("#num-queries");
  const v = $("#num-queries-val");
  const update = () => { v.textContent = s.value; };
  s.addEventListener("input", update);
  update();
}

function bindPresets() {
  document.querySelectorAll(".chip[data-preset]").forEach((c) => {
    c.addEventListener("click", () => {
      $("#query-input").value = c.dataset.preset;
      $("#query-input").focus();
    });
  });
}

function setMode(mode) {
  document.querySelectorAll(".seg-btn").forEach((b) => {
    const active = b.dataset.mode === mode;
    b.classList.toggle("is-active", active);
    b.setAttribute("aria-checked", active ? "true" : "false");
  });
  $("#builtin-hint").hidden = mode !== "builtin";
  $("#ollama-fields").hidden = mode !== "ollama";
  $("#openai-fields").hidden = mode !== "openai";
  if (mode === "ollama") loadOllamaModels(currentOllamaHost());
}

function init() {
  bindNumQueries();
  bindPresets();
  document.querySelectorAll(".seg-btn").forEach((b) => {
    b.addEventListener("click", () => setMode(b.dataset.mode));
  });
  $("#run-query").addEventListener("click", runQuery);
  $("#run-compare").addEventListener("click", runCompare);
  $("#add-doc-form").addEventListener("submit", addDocument);
  $("#reset-btn").addEventListener("click", resetData);

  // Ollama host/model dynamic loading
  $("#ollama-host").addEventListener("change", onOllamaHostChange);
  $("#ollama-host-custom").addEventListener("change", () => loadOllamaModels(currentOllamaHost()));

  // File upload (single + batch)
  $("#btn-browse-single").addEventListener("click", () => $("#file-single").click());
  $("#btn-browse-batch").addEventListener("click", () => $("#file-batch").click());
  $("#file-single").addEventListener("change", (e) => { stageFiles(e.target.files); e.target.value = ""; });
  $("#file-batch").addEventListener("change", (e) => { stageFiles(e.target.files); e.target.value = ""; });
  $("#btn-import").addEventListener("click", importFiles);

  loadHealth();
  loadDocuments();
}

document.addEventListener("DOMContentLoaded", init);
