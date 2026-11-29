# How to Use — RAG-Fusion Project

**NLP Final Course Project** · Mohammad Cheraghi (`Daneshju: Mohammad Cheraghi`)
**Paper**: Zackary Rackauckas, *RAG-Fusion: a New Take on Retrieval-Augmented Generation*, [arXiv:2402.03367](https://arxiv.org/abs/2402.03367) (2024).

This guide covers running, configuring, and using the project end-to-end — the FastAPI server, the interactive REST API (`/docs`), and the web GUI (`/ui`).

---

## 1. Overview & Architecture Summary

RAG-Fusion improves on standard ("Naive") RAG, which retrieves from a single raw query and can miss complementary perspectives. RAG-Fusion instead:

1. **Multi-Query Generation** — reformulates one user query into several angle-specific queries.
2. **Multi-Retrieval** — runs vector search (TF-IDF + cosine similarity) for every query.
3. **Reciprocal Rank Fusion (RRF)** — merges all ranked lists into one consensus ranking using ordinal ranks with smoothing constant **k = 60**.
4. **Grounded synthesis** — selects the top fused documents and produces a cited final answer.

### Project layout

| Path | Purpose |
|------|---------|
| `core/vector_store.py` | In-memory TF-IDF vector store + cosine similarity search |
| `core/query_generator.py` | Multi-angle query expansion engine (`builtin` / `ollama` / `openai`) |
| `core/rrf.py` | Reciprocal Rank Fusion algorithm and score breakdown formatter |
| `core/rag_fusion.py` | End-to-end `RAGFusionPipeline` (fusion, standard RAG, comparison) |
| `main.py` | FastAPI app, Pydantic schemas, all endpoints, and the `/ui` route |
| `static/index.html` · `static/style.css` · `static/app.js` | The single-page web GUI (no build tooling, fully offline) |
| `data/sample_docs.json` | 12 default NLP/IR knowledge-base documents |
| `test_api.py` | Automated test suite (RRF math, vector store, query generation, endpoints) |
| `requirements.txt` | Python dependencies |

The server keeps the knowledge base **in memory**: documents are loaded from `data/sample_docs.json` at startup and are reset/added at runtime via the API or GUI.

---

## 2. Prerequisites & Setup

- **Python 3.10+** (verified on 3.12).
- Internet access only for installing packages (and only if you choose the `openai` runtime mode). The `builtin` mode runs fully offline.

### 1. Create and activate a virtual environment

**Windows (PowerShell):**
```powershell
cd rag_fusion_project
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
cd rag_fusion_project
python -m venv venv
source venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

`requirements.txt` installs: `fastapi`, `uvicorn`, `pydantic`, `scikit-learn`, `numpy`, and `httpx`.

---

## 3. Running Tests & Starting the Server

> **Double-click launchers (Windows):** for a live demo, just double-click **`run_demo.bat`** to start the server on port `8050` and auto-open the GUI, or **`run_tests.bat`** to run the test suite. Both scripts activate `venv\Scripts\activate.bat` if a `venv/` folder exists (otherwise they use global Python), change to their own folder automatically, and keep the window open on completion.

### Run the automated test suite

```bash
python test_api.py
```

This runs 5 test groups and ends with `ALL TESTS PASSED WITH 100% SUCCESS!` if everything is correct:

1. RRF mathematical precision (checked against manual ground truth).
2. VectorStore indexing & cosine search.
3. MultiQueryGenerator diversity.
4. FastAPI endpoints (root, health, documents, query, compare, reset).
5. `/ui` endpoint + per-request runtime configuration.

### Launch the FastAPI server

```bash
uvicorn main:app --reload --port 8000
```

| URL | What it is |
|-----|-----------|
| `http://127.0.0.1:8000/` | API root / project metadata |
| `http://127.0.0.1:8000/docs` | Interactive Swagger UI (REST API) |
| `http://127.0.0.1:8000/redoc` | ReDoc API documentation |
| `http://127.0.0.1:8000/ui` | The web GUI |

> **Port note (Windows):** if port `8000` is blocked (for example `[WinError 10013] An attempt was made to access a socket in a way forbidden by its access permissions`), start on a different port and use that port in every URL:
>
> ```bash
> uvicorn main:app --reload --port 8050
> ```
>
> Then use `http://127.0.0.1:8050/ui` and `http://127.0.0.1:8050/docs`. The rest of this guide uses `8050` as the example port.

---

## 4. Using the Web GUI (`/ui`)

Open **`http://127.0.0.1:8050/ui`** (change the port to match your server).

The header shows the service status pill (**Healthy** / **Offline**), the indexed document count, and the RRF constant (**k=60**).

### 4.1 Switch the runtime / LLM mode

The **"Runtime & LLM Mode"** panel (top-left) is a segmented control with three modes. Switching modes shows/hides the matching settings and changes what the backend uses to generate query variations.

| Mode | What it does | Required settings |
|------|-------------|-------------------|
| **Offline** (`builtin`) | Runs locally with zero external dependencies — no internet, API key, or external LLM. Uses the built-in linguistic/aspect expansion engine. | None |
| **Local LLM** (`ollama`) | Generates queries with a local Ollama model. | Host URL (default `http://localhost:11434`), model name (e.g. `llama3.2` or `mistral`) |
| **API Key** (`openai`) | Generates queries via the OpenAI API. | API key, model name (e.g. `gpt-4o-mini`) |

**Graceful fallback:** if **Ollama** is unreachable (not running, wrong host/model), or if **OpenAI** mode is selected with no API key, the pipeline **automatically falls back to the offline `builtin` generator** and the query still succeeds. The results area shows an amber notice ("Ollama unreachable — fell back to built-in…") when this happens, so the demo never hard-crashes.

### 4.2 Manage the knowledge base

The **"Knowledge Base"** panel (left sidebar) lets you:

- **View indexed documents** — the current list loads automatically, showing each document's title, ID, and category. The count is also shown above the list.
- **Add a document** — fill in **Doc ID** (required), **Content** (required), and optionally **Title**, **Category**, and **Source**, then click **Add document**. This calls `POST /api/documents` and re-indexes immediately.
- **Check health/count** — the header pill and the "documents" chip reflect `GET /health` and the live index.
- **Reset** — click **Reset samples** to restore the default **12** curated documents (calls `POST /api/reset-data`).

### 4.3 Ask a question and run the pipeline

In the **"Ask the Pipeline"** panel (main column):

1. Type a query, or click a **preset** chip (e.g. **Word2Vec/GloVe vs BERT**, **Self-attention**, **Hallucination**, **RRF vs naive RAG**).
2. Adjust **Queries** (number of query variations, 1–10) and **Top-K** (number of top documents, 1–20).
3. Choose a run mode:
   - **Run RAG-Fusion** → single pipeline run (`POST /api/rag/query`).
   - **Full Comparison** → runs Standard RAG *and* RAG-Fusion side by side (`POST /api/rag/compare`).

### 4.4 Reading the 4 pipeline stages

Results render as numbered stage cards:

1. **Multi-Query Generation** — the original query (marked `Q1 · original`) plus all generated reformulated/angle-specific queries.
2. **Multi-Retrieval** — for each query, the retrieved documents with their **rank** badge (rank 1 highlighted) and cosine similarity score.
3. **Reciprocal Rank Fusion (RRF)** — a table of fused documents showing **RRF score**, final **rank**, **contributing queries**, **individual ranks** per query, and the math breakdown `1/(60+rank) + … = rrf_score` (k = 60).
4. **Final Output & Comparison** — the synthesized grounded answer with `[doc_id]` citations and the selected context documents. In **Full Comparison** mode this stage shows a **Jaccard similarity** metric bar, **shared doc IDs**, a highlighted **"novel in Fusion"** callout (documents RAG-Fusion surfaced that Standard RAG missed), and side-by-side Standard RAG vs. RAG-Fusion panels.

While a request is running, the buttons disable and a loading spinner + skeleton is shown. Empty states and error blocks appear when there is no data or the request fails.

---

## 5. Using the Interactive REST API (`/docs`)

Open **`http://127.0.0.1:8050/docs`** for the Swagger UI, where every endpoint can be tried interactively. All endpoints (except the UI page) accept/return JSON.

### Endpoint summary

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/` | Project metadata, author, status |
| `GET` | `/health` | Index health, document count, RRF constant |
| `GET` | `/ui` | Serves the web GUI (HTML) |
| `GET` | `/api/documents` | List all indexed documents |
| `POST` | `/api/documents` | Add a document (re-indexes) |
| `POST` | `/api/rag/query` | Run the RAG-Fusion pipeline |
| `POST` | `/api/rag/compare` | Run Standard RAG vs. RAG-Fusion comparison |
| `POST` | `/api/reset-data` | Reset to the 12 default sample documents |

> Static assets are served at `/static/app.js` and `/static/style.css`.

### Sample requests

**Add a document** — `POST /api/documents` (returns `201`):
```json
{
  "doc_id": "doc_custom_vit",
  "title": "Vision Transformers (ViT)",
  "category": "Computer Vision & NLP",
  "text": "Vision Transformers apply a standard Transformer encoder to sequences of non-overlapping image patches.",
  "metadata": { "source": "Dosovitskiy et al. (2020)" }
}
```

**Single RAG-Fusion query** — `POST /api/rag/query`:
```json
{
  "query": "How does Reciprocal Rank Fusion improve retrieval in RAG-Fusion?",
  "num_queries": 4,
  "top_k": 3,
  "retrieval_limit_per_query": 5,
  "mode": "builtin"
}
```

**Full comparison** — `POST /api/rag/compare`:
```json
{
  "query": "Compare word embeddings such as Word2Vec and GloVe with BERT representations",
  "num_queries": 4,
  "top_k": 3,
  "mode": "builtin"
}
```

**Runtime mode variants** — add the matching fields to either query endpoint:

*Local LLM (Ollama):*
```json
{
  "mode": "ollama",
  "ollama_url": "http://localhost:11434",
  "ollama_model": "llama3.2"
}
```

*OpenAI API:*
```json
{
  "mode": "openai",
  "openai_api_key": "sk-…",
  "openai_model": "gpt-4o-mini"
}
```

**Runtime-mode fields** (all optional, defaults shown):

| Field | Default | Notes |
|-------|---------|-------|
| `mode` | `"builtin"` | One of `"builtin"`, `"ollama"`, `"openai"` |
| `ollama_url` | `"http://localhost:11434"` | Host URL only (the server appends `/api/generate`) |
| `ollama_model` | `"llama3.2"` | Ollama model name |
| `openai_api_key` | `null` | Sent per-request; never logged or echoed back |
| `openai_model` | `"gpt-4o-mini"` | OpenAI model name |

The response `metrics` object includes `provider` and `llm_used` so you can tell which generator produced the queries (and whether it fell back to `builtin`).

---

## 6. Troubleshooting

| Symptom | Likely cause | Fix |
|---------|-------------|-----|
| `[WinError 10013]` when starting uvicorn on port `8000` | Port `8000` is blocked/reserved (e.g. by Hyper-V or another service) | Start on another port: `uvicorn main:app --reload --port 8050`, and use `:8050` in all URLs |
| Server starts but `/ui` or `/docs` won't open | Wrong port in the URL | Match the URL port to the `--port` flag |
| Amber "Ollama unreachable" notice in the GUI | Ollama isn't running, or wrong host/model | Start Ollama (`ollama serve`) and confirm the model is pulled (`ollama pull llama3.2`); check the host URL matches |
| OpenAI mode always falls back to offline | Empty or invalid API key | Enter a valid key in the GUI, or set `openai_api_key` in the request |
| `422` validation error from `POST /api/rag/query` or `/compare` | Empty/missing `query`, or `num_queries`/`top_k` out of range | Provide a non-empty `query`; keep `num_queries` 1–10 and `top_k` 1–20 |
| `POST /api/documents` returns `422` | Missing required `doc_id` or `text` | Supply both `doc_id` and `text` |
| `400` "Vector store is empty" | Index has no documents | Call `POST /api/reset-data` (or click **Reset samples**) to reload the 12 defaults |
| Tests fail to import `fastapi` / `sklearn` | Dependencies not installed | Activate the venv and run `pip install -r requirements.txt` |
