# RAG-Fusion: a New Take on Retrieval-Augmented Generation

**NLP Final Course Project**  
**Author**: Mohammad Cheraghi  
**Paper Reference**: Zackary Rackauckas, *RAG-Fusion: a New Take on Retrieval-Augmented Generation*, [arXiv:2402.03367](https://arxiv.org/abs/2402.03367) (2024).

---

## 1. Executive Summary & Paper Overview

Traditional Retrieval-Augmented Generation (**Naive RAG**) relies on a linear query-retrieval pipeline:
1. The user inputs a single raw prompt.
2. The prompt is converted into a single vector embedding.
3. A vector store retrieves the top-$k$ nearest neighbors by cosine similarity.
4. An LLM generates an answer conditioned on those retrieved chunks.

### The Critical Bottlenecks of Naive RAG
- **Query Sensitivity**: Raw human queries are often brief, vague, or linguistically ambiguous. Small differences in phrasing lead to wildly divergent vector representations.
- **Single-Perspective Blindspot**: Complex questions require multiple facets of information (definitions, mechanisms, edge cases, comparisons). A single vector lookup only retrieves passages clustered in one localized semantic neighborhood.
- **Score Scale Instability**: Cosine distances and similarity score distributions fluctuate dramatically between queries, making hard distance thresholds unreliable.
- **Hallucination Triggering**: If the top-$k$ passages contain irrelevant or outlier chunks, the generative model risks producing hallucinations or ungrounded responses.

### The RAG-Fusion Solution
Proposed by Zackary Rackauckas (2024), **RAG-Fusion** introduces a multi-stage retrieval and ranking architecture:
1. **Multi-Query Generation**: Translates the user's initial query into multiple distinct queries from different conceptual angles (e.g., definitions, underlying mechanics, comparative trade-offs, and practical applications).
2. **Multi-Vector Retrieval**: Queries the vector database for every generated query variation.
3. **Reciprocal Rank Fusion (RRF)**: Merges all retrieval rankings into a single, robust consensus ranking using ordinal positions rather than raw distance scores.
4. **Context Consolidation & Grounded Synthesis**: Passes the top consensus documents to the synthesizer with explicit `[doc_id]` citation attribution, reducing single-vector bias and hallucination risk.

---

## 2. Reciprocal Rank Fusion (RRF) Mathematical Formulation

Reciprocal Rank Fusion was pioneered by Cormack, Clarke, and Buettcher (SIGIR 2009) for meta-search engines and adopted in RAG-Fusion.

### The Formula
$$\text{RRF\_Score}(d \in D) = \sum_{q \in Q} \frac{1}{k + r(d, q)}$$

Where:
- $Q$: The set of all queries (the original user query + generated variations).
- $D$: The union of all documents retrieved across all queries.
- $r(d, q)$: The 1-based ordinal rank of document $d$ in the retrieved results for query $q$ (if document $d$ was not retrieved for query $q$, its contribution is $0$).
- $k$: The smoothing constant hyperparameter, set to **$k = 60$** following empirical IR literature.

### Why $k = 60$?
1. **Dampening Extreme Outliers**: Without $k$ (i.e., $1/r$), rank 1 yields $1.0$ while rank 2 drops sharply to $0.5$ (a 50% drop). With $k=60$:
   - Rank 1: $\frac{1}{61} \approx 0.01639$
   - Rank 2: $\frac{1}{62} \approx 0.01613$
   This prevents a single fluke top-1 match from dominating a document that consistently ranks in top positions across multiple query angles.
2. **Consensus Rewarding**: Documents appearing across multiple query variations accumulate reciprocal rank fractions ($\sum \frac{1}{k + r}$), allowing multi-angle consensus to outrank isolated matches.
3. **Scale Invariance**: Because RRF operates strictly on **ordinal ranks** rather than raw similarity scores, it avoids normalization issues across disparate query distributions.

---

## 3. System Architecture

```mermaid
flowchart TD
    User([User Query]) --> MQG[MultiQueryGenerator<br/>Builtin / Ollama / OpenAI]
    
    subgraph Multi-Query Expansion
        MQG --> Q0[Q1: Original Query]
        MQG --> Q1[Q2: Architectural / Mechanism]
        MQG --> Q2[Q3: Definitional & Principles]
        MQG --> Q3[Q4..Qn: Comparative & Applied]
    end

    subgraph Multi-Vector Retrieval
        Q0 --> VS[In-Memory VectorStore<br/>TF-IDF 1-2 ngrams & Cosine]
        Q1 --> VS
        Q2 --> VS
        Q3 --> VS
        VS --> R0[Ranked List 1]
        VS --> R1[Ranked List 2]
        VS --> R2[Ranked List 3]
        VS --> R3[Ranked List n]
    end

    subgraph Consensus & Re-ranking
        R0 --> RRF[Reciprocal Rank Fusion k=60]
        R1 --> RRF
        R2 --> RRF
        R3 --> RRF
        RRF --> FusedList[Consensus Fused Ranking]
    end

    subgraph Context Selection & Synthesis
        FusedList --> TopK[Top-K Context Chunks]
        TopK --> Synth[Grounded Answer Synthesizer]
        Synth --> FinalAns([Final Synthesized Answer with Citations])
    end

```

---

## 4. Key Features

* **Interactive Web Dashboard (`/ui`)**: Visualizes all 4 pipeline stages step-by-step—from generated query angles and per-query retrieval lists to the RRF arithmetic breakdown table (`1/(60+r)`) and grounded final answer.
* **Three Runtime Modes**:
* **Offline (`builtin`)**: Deterministic, zero-dependency query expansion using domain-specific NLP term expansion and structural reformulation.
* **Local LLM (`ollama`)**: Connects to a local Ollama instance (`http://127.0.0.1:11434`), dynamically fetches installed models via `/api/ollama/models`, and falls back gracefully if unreachable.
* **API Key (`openai`)**: Supports OpenAI-compatible chat completion models per request without storing or logging API keys.


* **Knowledge Base & File Import**: Preloaded with 12 curated NLP & RAG reference documents (`data/sample_docs.json`), plus single/batch file upload (`.txt`, `.md`, `.json`, `.csv`), manual document insertion, and one-click sample reset.
* **Standard RAG vs. RAG-Fusion Comparison**: Side-by-side comparison mode reporting **Jaccard similarity**, shared document IDs, and **`novel_in_fusion`** discoveries missed by single-query search.

---

## 5. Project Directory Structure

```text
rag_fusion_project/
│
├── core/
│   ├── __init__.py           # Package exports
│   ├── vector_store.py       # In-memory TF-IDF (unigram/bigram) vector store & cosine search
│   ├── rrf.py                # Reciprocal Rank Fusion algorithm (k=60)
│   ├── query_generator.py    # Multi-angle query expansion engine (builtin / ollama / openai)
│   └── rag_fusion.py         # End-to-end RAG-Fusion & Standard RAG comparison pipeline
│
├── static/
│   ├── index.html            # Web GUI structure (/ui)
│   ├── style.css             # Dark technical dashboard styling
│   ├── app.js                # State management, API calls, and UI event handlers
│   └── render.js             # Pure rendering functions for pipeline stages & RRF breakdown
│
├── data/
│   └── sample_docs.json      # 12 curated NLP & IR reference documents
│
├── main.py                   # FastAPI application, REST endpoints, and static UI mount
├── test_api.py               # Automated unit & API endpoint test suite
├── run_demo.bat              # Windows one-click server & browser launcher (port 8050)
├── run_tests.bat             # Windows one-click automated test runner
├── HOW_TO_USE.md             # Detailed setup, GUI, and API usage guide
├── requirements.txt          # Python dependencies
└── README.md                 # Project documentation

```

---

## 6. Getting Started & Installation

### Prerequisites

* Python 3.10+
* Virtual environment (`venv` recommended)

### 1. Setup & Install Dependencies

```bash
cd rag_fusion_project
python -m venv venv

# Windows:
venv\Scripts\activate
# Linux / macOS:
source venv/bin/activate

pip install -r requirements.txt

```

### 2. Run Automated Verification Tests

* **Windows (one-click)**: Double-click `run_tests.bat`
* **Command line**:
```bash
python test_api.py

```



The test suite verifies analytical RRF score precision, TF-IDF indexing and edge cases, query expansion diversity, runtime provider fallback, file import parsing, and FastAPI endpoints.

### 3. Launch the Application

* **Windows (one-click)**: Double-click `run_demo.bat`
* **Command line**:
```bash
python -m uvicorn main:app --host 127.0.0.1 --port 8050

```



Once running, open:

* **Web GUI**: `http://127.0.0.1:8050/ui`
* **Interactive API Docs (Swagger UI)**: `http://127.0.0.1:8050/docs`
* **ReDoc**: `http://127.0.0.1:8050/redoc`

---

## 7. API Reference & Examples

### Health & Metadata

* `GET /` : Returns project metadata, author info, and active document count.
* `GET /health` : Returns vector store readiness, indexed document count, and RRF hyperparameter (`k=60`).

### Document & Knowledge Base Management

* `GET /api/documents` : Lists all documents currently indexed in the vector store.
* `POST /api/documents` : Adds a single document manually and updates the TF-IDF index.
* `POST /api/documents/import` : Imports single or multiple `.txt`, `.md`, `.json`, or `.csv` files into the knowledge base.
* `POST /api/reset-data` : Resets the index back to the default 12 NLP sample documents.
* `GET /api/ollama/models?host=http://127.0.0.1:11434` : Queries the local Ollama `/api/tags` endpoint to list available models.

### Execute RAG-Fusion Pipeline (`POST /api/rag/query`)

```bash
curl -X POST "[http://127.0.0.1:8050/api/rag/query](http://127.0.0.1:8050/api/rag/query)" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "How does Reciprocal Rank Fusion improve retrieval in RAG systems?",
    "num_queries": 4,
    "top_k": 3,
    "retrieval_limit_per_query": 5,
    "llm_provider": "builtin"
  }'

```

### Side-by-Side Comparison (`POST /api/rag/compare`)

Runs both **Standard Naive RAG** and **RAG-Fusion** on the exact same query and returns comparative metrics (`standard_doc_ids`, `fusion_doc_ids`, `novel_in_fusion`, `jaccard_similarity`, and per-document RRF arithmetic breakdowns):

```bash
curl -X POST "[http://127.0.0.1:8050/api/rag/compare](http://127.0.0.1:8050/api/rag/compare)" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "Compare word embeddings such as Word2Vec and GloVe with BERT representations",
    "num_queries": 4,
    "top_k": 3,
    "llm_provider": "builtin"
  }'

```

---

## 8. License & Academic Integrity

Developed as the final project for the NLP Course by **Mohammad Cheraghi**.

Code is modular, cleanly structured, and reproducible offline or with local/cloud LLM providers.
