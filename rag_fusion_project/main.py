"""
FastAPI Server for RAG-Fusion: a New Take on Retrieval-Augmented Generation.
Author: Mohammad Cheraghi (Daneshju: Mohammad Cheraghi)
Paper: Zackary Rackauckas (arXiv:2402.03367, 2024)
Course: NLP Course Final Project
"""

import os
import re
import json
import csv
import io
import urllib.request
import urllib.error
from contextlib import asynccontextmanager
from typing import List, Dict, Any, Optional, Literal
from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from core.vector_store import VectorStore
from core.query_generator import MultiQueryGenerator
from core.rag_fusion import RAGFusionPipeline

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SAMPLE_DATA_PATH = os.path.join(BASE_DIR, "data", "sample_docs.json")
STATIC_DIR = os.path.join(BASE_DIR, "static")

# Core singletons
vector_store = VectorStore()
query_generator = MultiQueryGenerator()
pipeline = RAGFusionPipeline(vector_store=vector_store, query_generator=query_generator, rrf_k=60)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: Load default sample docs
    if os.path.exists(SAMPLE_DATA_PATH):
        count = vector_store.load_from_json(SAMPLE_DATA_PATH)
        print(f"[Startup] Loaded {count} sample documents into VectorStore from {SAMPLE_DATA_PATH}")
    else:
        print(f"[Startup Warning] Sample data not found at {SAMPLE_DATA_PATH}")
    yield
    # Shutdown logic (if any)
    print("[Shutdown] Cleaning up resources.")


app = FastAPI(
    title="RAG-Fusion API - NLP Final Course Project (Mohammad Cheraghi)",
    description=(
        "Production-grade implementation of **RAG-Fusion: a New Take on Retrieval-Augmented Generation** "
        "(Zackary Rackauckas, arXiv:2402.03367, 2024).\n\n"
        "**Student**: Mohammad Cheraghi (Daneshju: Mohammad Cheraghi)\n"
        "**Key Features**:\n"
        "- Multi-Query generation across diverse semantic angles\n"
        "- Vector passage retrieval using TF-IDF & Cosine Similarity\n"
        "- Reciprocal Rank Fusion (RRF) rank aggregation with smoothing constant k=60\n"
        "- Side-by-side comparison against Standard Naive RAG\n"
        "- Grounded answer synthesis with verifiable source citations"
    ),
    version="1.0.0",
    lifespan=lifespan
)

# Enable CORS for frontend or local integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==========================================
# Pydantic Schemas
# ==========================================

class RuntimeConfig(BaseModel):
    """Per-request runtime / LLM query-generation configuration."""
    mode: Literal["builtin", "ollama", "openai"] = Field(
        default="builtin",
        description="Query-generation mode: builtin (offline), ollama (local LLM), or openai (API key)."
    )
    ollama_url: str = Field(default="http://localhost:11434", description="Ollama host URL")
    ollama_model: str = Field(default="llama3.2", description="Ollama model name")
    openai_api_key: Optional[str] = Field(default=None, description="OpenAI API key (never echoed back)")
    openai_model: str = Field(default="gpt-4o-mini", description="OpenAI model name")


class DocumentRequest(BaseModel):
    doc_id: str = Field(..., description="Unique document identifier", example="doc_custom_1")
    text: str = Field(..., description="Full text content of document", example="Transformers utilize multi-head attention.")
    title: Optional[str] = Field(None, description="Document title", example="Custom Transformer Notes")
    category: Optional[str] = Field(None, description="Document topic category", example="Deep Learning")
    metadata: Optional[Dict[str, Any]] = Field(default_factory=dict, description="Additional custom metadata")


class QueryRequest(RuntimeConfig):
    query: str = Field(..., min_length=1, description="User search query", example="How does Reciprocal Rank Fusion work in RAG-Fusion?")
    num_queries: int = Field(default=4, ge=1, le=10, description="Total number of query variations to generate")
    top_k: int = Field(default=3, ge=1, le=20, description="Number of top fused documents to return in context")
    retrieval_limit_per_query: int = Field(default=5, ge=1, le=20, description="Retrieval candidates per query")


class CompareRequest(RuntimeConfig):
    query: str = Field(..., min_length=1, description="User search query to compare", example="What are the weaknesses of naive RAG compared to RAG-Fusion?")
    num_queries: int = Field(default=4, ge=1, le=10, description="Number of queries for RAG-Fusion")
    top_k: int = Field(default=3, ge=1, le=20, description="Number of top documents for each pipeline")


class ImportFile(BaseModel):
    filename: str = Field(..., description="Original file name (used to derive doc_id/title)")
    content: str = Field(..., description="Raw text content of the file")


class ImportRequest(BaseModel):
    files: List[ImportFile] = Field(..., description="One or more file contents to import")


# ==========================================
# Endpoints
# ==========================================

def _build_query_generator(cfg: RuntimeConfig) -> MultiQueryGenerator:
    """Build a MultiQueryGenerator from a request's runtime config.

    The Ollama host URL from the GUI is completed to the /api/generate endpoint.
    The OpenAI API key is used only for the outbound request and never logged.
    """
    ollama_url = cfg.ollama_url.rstrip("/") + "/api/generate"
    return MultiQueryGenerator(
        provider=cfg.mode,
        ollama_url=ollama_url,
        ollama_model=cfg.ollama_model,
        openai_api_key=cfg.openai_api_key,
        openai_model=cfg.openai_model,
    )


def _sanitize_doc_id(name: str) -> str:
    """Convert a filename / identifier into a safe document ID."""
    base = re.sub(r"[^A-Za-z0-9_\-]+", "_", (name or "")).strip("_").lower()
    return base or "doc"


def _parse_import_file(filename: str, content: str) -> List[Dict[str, Any]]:
    """Parse uploaded file content into a list of {doc_id, text, metadata} docs.

    Supports:
      - .txt / .md            -> one document (title = file stem)
      - .json                 -> a list, a single doc object, or a {doc_id: doc} map
      - .csv                  -> one document per row
    """
    stem = os.path.splitext(os.path.basename(filename or "document.txt"))[0]
    ext = os.path.splitext(filename or "")[1].lower()

    def make_doc(doc_id, text, title=None, category=None, meta=None):
        md = {"source": filename}
        if title:
            md["title"] = title
        if category:
            md["category"] = category
        if meta:
            md.update(meta)
        return {"doc_id": _sanitize_doc_id(doc_id), "text": (text or "").strip(), "metadata": md}

    if ext == ".json":
        data = json.loads(content)
        if isinstance(data, dict):
            if "documents" in data:
                docs = data["documents"]
            elif "doc_id" in data or "text" in data or "content" in data:
                docs = [data]
            else:
                docs = list(data.values())
        else:
            docs = data
        if not isinstance(docs, list):
            docs = [docs]
        out = []
        for i, item in enumerate(docs):
            if isinstance(item, str):
                out.append(make_doc(f"{stem}_{i + 1}", item))
            elif isinstance(item, dict):
                doc_id = item.get("doc_id") or item.get("id") or f"{stem}_{i + 1}"
                text = item.get("text") or item.get("content") or ""
                if text.strip():
                    out.append(make_doc(doc_id, text, item.get("title"), item.get("category"), item.get("metadata")))
        return out

    if ext == ".csv":
        rows = list(csv.DictReader(io.StringIO(content)))
        out = []
        for i, row in enumerate(rows):
            doc_id = row.get("doc_id") or row.get("id") or f"{stem}_{i + 1}"
            text = row.get("text") or row.get("content") or row.get("body") or ""
            if not text.strip():
                text = " ".join(f"{k}: {v}" for k, v in row.items() if v)
            if text.strip():
                out.append(make_doc(doc_id, text, row.get("title") or row.get("name"), row.get("category")))
        return out

    # .txt, .md, and anything else -> a single document
    return [make_doc(stem, content, title=stem)]


@app.get("/", tags=["General"])
async def root():
    """Returns project metadata, author info, and operational status."""
    return {
        "project": "RAG-Fusion: a New Take on Retrieval-Augmented Generation",
        "paper_reference": "Zackary Rackauckas (arXiv:2402.03367, 2024)",
        "author": "Mohammad Cheraghi",
        "author_label": "Daneshju: Mohammad Cheraghi",
        "course": "NLP Course Final Project",
        "status": "online",
        "docs_url": "/docs",
        "indexed_documents": vector_store.total_documents
    }


@app.get("/health", tags=["General"])
async def health():
    """Health check endpoint providing vector store diagnostics."""
    return {
        "status": "healthy",
        "total_indexed_documents": vector_store.total_documents,
        "is_indexed": vector_store._is_indexed,
        "rrf_smoothing_constant_k": pipeline.rrf_k
    }


@app.get("/api/documents", tags=["Document Management"])
async def list_documents():
    """List all indexed documents currently stored in the vector store."""
    docs = vector_store.get_all_documents()
    return {
        "total": len(docs),
        "documents": docs
    }


@app.post("/api/documents", status_code=status.HTTP_201_CREATED, tags=["Document Management"])
async def add_document(payload: DocumentRequest):
    """Add a new document to the vector store and re-index."""
    meta = payload.metadata or {}
    if payload.title:
        meta["title"] = payload.title
    if payload.category:
        meta["category"] = payload.category

    vector_store.add_document(
        doc_id=payload.doc_id,
        text=payload.text,
        metadata=meta
    )

    return {
        "message": f"Document '{payload.doc_id}' indexed successfully.",
        "total_documents": vector_store.total_documents
    }


@app.post("/api/rag/query", tags=["RAG Execution"])
async def execute_rag_fusion(payload: QueryRequest):
    """
    Execute full RAG-Fusion pipeline:
    1. Multi-query generation (reformulations and perspective expansions)
    2. Vector search for each query
    3. Reciprocal Rank Fusion (RRF) with k=60
    4. Top context selection & grounded answer synthesis
    """
    if vector_store.total_documents == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Vector store is empty. Please index documents or call /api/reset-data."
        )

    result = pipeline.run_rag_fusion(
        query=payload.query,
        num_queries=payload.num_queries,
        top_k=payload.top_k,
        retrieval_limit_per_query=payload.retrieval_limit_per_query,
        query_generator=_build_query_generator(payload)
    )
    return result


@app.post("/api/rag/compare", tags=["RAG Execution"])
async def compare_rag_methods(payload: CompareRequest):
    """
    Execute side-by-side comparison between Standard Naive RAG and RAG-Fusion on the same query.
    Highlights retrieval overlap, novel discoveries, and RRF ranking justifications.
    """
    if vector_store.total_documents == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Vector store is empty. Please index documents or call /api/reset-data."
        )

    result = pipeline.compare(
        query=payload.query,
        num_queries=payload.num_queries,
        top_k=payload.top_k,
        query_generator=_build_query_generator(payload)
    )
    return result


@app.post("/api/reset-data", tags=["Document Management"])
async def reset_sample_data():
    """Reset vector store back to the default sample knowledge base."""
    if not os.path.exists(SAMPLE_DATA_PATH):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Sample data file not found."
        )

    vector_store.clear()
    count = vector_store.load_from_json(SAMPLE_DATA_PATH)
    return {
        "message": f"Vector store reset successfully. Indexed {count} default documents.",
        "total_documents": count
    }


@app.get("/api/ollama/models", tags=["Runtime Config"])
def list_ollama_models(host: str = "http://localhost:11434"):
    """Proxy to Ollama's /api/tags to list locally available models (avoids browser CORS)."""
    url = host.rstrip("/") + "/api/tags"
    try:
        req = urllib.request.Request(url, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=2.5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        models = sorted({str(m.get("name", "")) for m in data.get("models", []) if m.get("name")})
        return {"host": host, "models": models}
    except urllib.error.URLError as e:
        raise HTTPException(status_code=502, detail=f"Ollama unreachable at {host}: {e.reason}")
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Failed to query Ollama: {e}")


@app.post("/api/documents/import", status_code=status.HTTP_201_CREATED, tags=["Document Management"])
def import_documents(payload: ImportRequest):
    """Import documents from uploaded text/JSON/CSV file contents (single or batch)."""
    results = []
    docs_to_add: List[Dict[str, Any]] = []

    for f in payload.files:
        filename = f.filename or "document.txt"
        try:
            if not f.content or not f.content.strip():
                raise ValueError("empty file")
            docs = _parse_import_file(filename, f.content)
            if not docs:
                raise ValueError("no documents parsed from file")
            docs_to_add.extend(docs)
            results.append({
                "filename": filename,
                "documents_added": len(docs),
                "doc_ids": [d["doc_id"] for d in docs]
            })
        except Exception as e:
            results.append({
                "filename": filename,
                "documents_added": 0,
                "doc_ids": [],
                "error": str(e)
            })

    if docs_to_add:
        vector_store.add_documents(docs_to_add)

    return {
        "message": f"Imported {len(docs_to_add)} document(s) from {len(payload.files)} file(s).",
        "total_documents": vector_store.total_documents,
        "results": results
    }


# ==========================================
# UI
# ==========================================

@app.get("/ui", tags=["General"], include_in_schema=False)
async def serve_ui():
    """Serve the single-page RAG-Fusion GUI."""
    index_path = os.path.join(STATIC_DIR, "index.html")
    if not os.path.exists(index_path):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="UI not found."
        )
    return FileResponse(index_path)


# Serve static assets (CSS/JS) referenced by the UI
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
