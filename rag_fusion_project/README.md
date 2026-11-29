# RAG-Fusion: a New Take on Retrieval-Augmented Generation
**NLP Final Course Project**  
**Student**: Mohammad Cheraghi (`Daneshju: Mohammad Cheraghi`)  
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
Proposed by Zackary Rackauckas (2024), **RAG-Fusion** introduces a two-tier paradigm shift:
1. **Multi-Query Generation**: Translates the user's initial query into multiple distinct queries from different conceptual angles (e.g., definitions, underlying mechanics, comparative trade-offs, and practical applications).
2. **Multi-Vector Retrieval**: Concurrently queries the vector database for every generated query variation.
3. **Reciprocal Rank Fusion (RRF)**: Merges all retrieval rankings into a single, robust consensus ranking using ordinal positions rather than raw distance scores.
4. **Context Consolidation & Grounded Synthesis**: Passes the top consensus documents to the generator with explicit citation attribution, eliminating single-vector bias.

---

## 2. Reciprocal Rank Fusion (RRF) Mathematical Formulation

Reciprocal Rank Fusion was pioneered by Cormack, Clarke, and Buettcher (SIGIR 2009) for meta-search engines and adopted in RAG-Fusion.

### The Formula
$$\text{RRF\_Score}(d \in D) = \sum_{q \in Q} \frac{1}{k + r(d, q)}$$

Where:
- $Q$: The set of all queries (the original user query + generated variations).
- $D$: The union of all documents retrieved across all queries.
- $r(d, q)$: The 1-based ordinal rank of document $d$ in the retrieved results for query $q$. (If document $d$ was not retrieved for query $q$, its contribution for that query is $0$).
- $k$: The smoothing constant hyperparameter, set to **$k = 60$** following empirical IR literature.

### Why $k = 60$?
1. **Dampening Extreme Outliers**: Without $k$ (i.e., $1/r$), rank 1 gives a score of $1.0$, while rank 2 drops sharply to $0.5$ (a 50% drop). With $k=60$:
   - Rank 1: $\frac{1}{61} \approx 0.01639$
   - Rank 2: $\frac{1}{62} \approx 0.01613$
   This prevents a fluke top-1 result from dominating a document that consistently appeared at ranks 2, 3, and 4 across multiple queries.
2. **Consensus Rewarding**: Documents appearing across multiple query perspectives accumulate reciprocal rank fractions ($\sum \frac{1}{k + r}$), allowing consensus to naturally outrank isolated matches.
3. **Scale Invariance**: Because RRF operates strictly on **ordinal ranks** (1st, 2nd, 3rd) rather than raw similarity floats, it eliminates normalization errors caused by disparate vector distributions.

---

## 3. System Architecture

```mermaid
flowchart TD
    User([User Query]) --> MQG[MultiQueryGenerator]
    
    subgraph Multi-Query Expansion
        MQG --> Q0[Q0: Original Query]
        MQG --> Q1[Q1: Architectural / Mechanism]
        MQG --> Q2[Q2: Definitional & Principles]
        MQG --> Q3[Q3: Comparative & Trade-offs]
    end

    subgraph Parallel Vector Retrieval
        Q0 --> VS[In-Memory VectorStore TF-IDF / Cosine]
        Q1 --> VS
        Q2 --> VS
        Q3 --> VS
        VS --> R0[Ranked List 0]
        VS --> R1[Ranked List 1]
        VS --> R2[Ranked List 2]
        VS --> R3[Ranked List 3]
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

## 4. Project Directory Structure

```
rag_fusion_project/
│
├── core/
│   ├── __init__.py           # Package exports
│   ├── vector_store.py       # In-memory TF-IDF vector store & cosine search
│   ├── rrf.py                # Reciprocal Rank Fusion algorithm (k=60)
│   ├── query_generator.py    # Multi-angle query expansion engine
│   └── rag_fusion.py         # End-to-end RAG-Fusion & comparison pipeline
│
├── data/
│   └── sample_docs.json      # 12 curated NLP & IR reference documents
│
├── main.py                   # FastAPI application with OpenAPI Swagger UI
├── test_api.py               # Comprehensive automated test suite
├── requirements.txt          # Python dependencies
└── README.md                 # Complete project documentation
```

---

## 5. Getting Started & Installation

### Prerequisites
- Python 3.10+
- Virtual environment (recommended)

### 1. Install Dependencies
```bash
cd c:\Users\Mohammad\Desktop\NLP_Assignment1\rag_fusion_project
pip install -r requirements.txt
```

### 2. Run Automated Verification Tests
```bash
python test_api.py
```
This runs tests for:
- Mathematical exactness of RRF scoring against analytical ground truth.
- Vector store TF-IDF indexing and edge cases.
- Multi-query expansion diversity.
- FastAPI endpoints via HTTPX `TestClient`.

### 3. Launch the FastAPI Server
```bash
uvicorn main:app --reload --port 8000
```
- Interactive API Documentation (Swagger UI): `http://localhost:8000/docs`
- Alternative Documentation (ReDoc): `http://localhost:8000/redoc`
- API Root: `http://localhost:8000/`

---

## 6. API Reference & Examples

### 1. Root & Health
- `GET /` : Returns author information, paper metadata, and status.
- `GET /health` : Returns vector store health, document counts, and RRF settings.

### 2. Document Management
#### `GET /api/documents`
Lists all documents currently indexed in the vector store.

#### `POST /api/documents`
Add a custom document to the vector store (triggers automatic re-indexing):
```bash
curl -X POST "http://localhost:8000/api/documents" \
  -H "Content-Type: application/json" \
  -d '{
    "doc_id": "doc_custom_transformers",
    "title": "Vision Transformers (ViT)",
    "category": "Computer Vision & NLP",
    "text": "Vision Transformers apply the standard Transformer encoder directly to sequences of non-overlapping image patches.",
    "metadata": {"author": "Dosovitskiy et al."}
  }'
```

#### `POST /api/reset-data`
Resets the index back to the default 12 curated NLP knowledge base documents.

---

### 3. Execute RAG-Fusion Pipeline
#### `POST /api/rag/query`
Executes multi-query generation, parallel retrieval, RRF ranking, and answer synthesis.

**Request Body**:
```json
{
  "query": "How does Reciprocal Rank Fusion improve retrieval in RAG systems?",
  "num_queries": 4,
  "top_k": 3,
  "retrieval_limit_per_query": 5
}
```

**Example Response**:
```json
{
  "mode": "rag_fusion",
  "original_query": "How does Reciprocal Rank Fusion improve retrieval in RAG systems?",
  "generated_queries": [
    "How does Reciprocal Rank Fusion improve retrieval in RAG systems?",
    "reciprocal rank fusion improve retrieval rag systems reciprocal rank fusion algorithm formula k=60 ranking smoothing constant retrieval augmented generation dense vector search external knowledge",
    "definition fundamentals and core principles of reciprocal rank fusion improve retrieval rag systems",
    "comparison limitations trade-offs and key differences in reciprocal rank fusion improve retrieval rag systems"
  ],
  "fused_ranking": [
    {
      "doc_id": "doc_rrf",
      "text": "Reciprocal Rank Fusion (RRF) is an unsupervised ranking fusion method developed by Cormack, Clarke, and Buettcher (SIGIR 2009)...",
      "metadata": {"title": "Reciprocal Rank Fusion (RRF) Algorithm and the k=60 Constant"},
      "rrf_score": 0.04878,
      "rank": 1,
      "contributing_queries": [
        "How does Reciprocal Rank Fusion improve retrieval in RAG systems?",
        "definition fundamentals and core principles...",
        "comparison limitations trade-offs..."
      ],
      "individual_ranks": {
        "How does Reciprocal Rank Fusion improve retrieval in RAG systems?": 1,
        "definition fundamentals and core principles...": 1,
        "comparison limitations trade-offs...": 2
      }
    }
  ],
  "synthesized_context": "[doc_rrf] Reciprocal Rank Fusion (RRF) Algorithm...",
  "final_answer": "### Synthesized Answer (RAG-Fusion Grounded)\n\n**Query**: ...\n\n**Key Findings & Evidence**:\n- Reciprocal Rank Fusion (RRF) is an unsupervised ranking fusion method... [doc_rrf]\n\n**RAG-Fusion Rationale**:\nThe documents above achieved highest Reciprocal Rank Fusion consensus...",
  "metrics": {
    "num_generated_queries": 4,
    "total_unique_docs_retrieved": 6,
    "selected_context_count": 3,
    "rrf_k": 60
  }
}
```

---

### 4. Side-by-Side Comparison (Standard RAG vs RAG-Fusion)
#### `POST /api/rag/compare`
Runs both Standard Naive RAG and RAG-Fusion on the exact same query, providing comparative metrics, Jaccard overlap, and explanation of novel discoveries.

**Request Body**:
```json
{
  "query": "Compare word embeddings such as Word2Vec and GloVe with BERT representations",
  "num_queries": 4,
  "top_k": 3
}
```

**Comparison Output Highlights**:
- `standard_doc_ids`: Document IDs retrieved by naive single-vector search.
- `fusion_doc_ids`: Document IDs prioritized by multi-query RRF consensus.
- `novel_in_fusion`: Relevant documents captured by RAG-Fusion that Standard RAG completely overlooked.
- `jaccard_similarity`: Quantifies the degree of alignment between both retrieval methods.
- `rrf_explanations`: Exact arithmetic breakdown of how each document accumulated its score (`1/(60 + r)`).

---

## 7. Presentation Guide for the Course Professor

When presenting this project to the professor, use the following structured outline:

### Slide 1: Introduction & Paper Motivation
- **Title**: RAG-Fusion: a New Take on Retrieval-Augmented Generation
- **Presenter**: Mohammad Cheraghi (`Daneshju: Mohammad Cheraghi`)
- **Paper**: Zackary Rackauckas (arXiv:2402.03367, 2024)
- **Problem Statement**: Standard RAG assumes a human query is optimal for vector search. In reality, human queries suffer from semantic ambiguity, single-vector myopia, and score variance.

### Slide 2: The Core Mechanism
- **Multi-Query Formulation**: Expanding the question into 4 complementary vectors (Mechanisms, Definitions, Comparisons, Applications).
- **Reciprocal Rank Fusion**: Re-ranking using $RRF(d) = \sum \frac{1}{60 + r(d, q)}$.
- **Why Rank > Distance**: Ranks are scale-invariant across search engines and vector representations.

### Slide 3: System Architecture & Implementation
- Zero brittle remote dependencies: Fully operational offline with TF-IDF vectorization and Scikit-Learn cosine similarity.
- Optional plug-and-play LLM providers (Ollama, OpenAI).
- Production-ready FastAPI architecture with clean Pydantic validation and full OpenAPI documentation.

### Slide 4: Live Demonstration
1. Open `http://localhost:8000/docs`.
2. Demonstrate `POST /api/rag/query` with an ambiguous technical query. Show how multi-query generation captures diverse perspectives.
3. Demonstrate `POST /api/rag/compare`. Highlight `novel_in_fusion` and show the mathematical score breakdown.
4. Run `python test_api.py` in the terminal to show 100% test pass rate with formal mathematical precision.

### Slide 5: Conclusion & Future Outlook
- RAG-Fusion significantly reduces hallucinations by ensuring multi-angle consensus.
- Future enhancements: Hybrid sparse-dense search (BM25 + Dense ColBERT vectors) coupled with RRF.

---

## 8. License & Academic Integrity
Developed as the final project for the NLP Course by **Mohammad Cheraghi**.  
Code is modular, cleanly structured, and adheres to the simplest, most robust implementation philosophy.
