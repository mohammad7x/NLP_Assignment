"""
Comprehensive Test Suite for RAG-Fusion Project.
Student: Mohammad Cheraghi (Daneshju: Mohammad Cheraghi)
Validates:
1. Exact mathematical correctness of Reciprocal Rank Fusion (RRF)
2. Vector store search & ranking
3. Multi-query generation logic
4. FastAPI endpoints via TestClient (FastAPI/HTTPX)
"""

import json
import math
from fastapi.testclient import TestClient
from main import app, vector_store
from core.rrf import reciprocal_rank_fusion
from core.vector_store import VectorStore
from core.query_generator import MultiQueryGenerator


def test_rrf_mathematical_precision():
    """
    Validates Reciprocal Rank Fusion calculation against manual ground truth.
    Formula: RRF_score(d) = sum(1 / (k + rank(d, q)))
    """
    print("\n[Test 1] Validating RRF Mathematical Precision...")
    k = 60

    # Synthetic multi-query results
    query_results = {
        "query_alpha": [
            {"doc_id": "doc_A", "text": "Doc A content", "rank": 1},
            {"doc_id": "doc_B", "text": "Doc B content", "rank": 2},
        ],
        "query_beta": [
            {"doc_id": "doc_B", "text": "Doc B content", "rank": 1},
            {"doc_id": "doc_C", "text": "Doc C content", "rank": 2},
        ]
    }

    fused = reciprocal_rank_fusion(query_results, k=k)

    # Expected scores:
    # Doc B: 1/(60+2) + 1/(60+1) = 1/62 + 1/61 = 0.016129032... + 0.016393442... = 0.03252247...
    # Doc A: 1/(60+1) = 0.01639344...
    # Doc C: 1/(60+2) = 0.01612903...
    expected_b = round(1.0 / 62.0 + 1.0 / 61.0, 6)
    expected_a = round(1.0 / 61.0, 6)
    expected_c = round(1.0 / 62.0, 6)

    doc_map = {d["doc_id"]: d for d in fused}

    assert doc_map["doc_B"]["rank"] == 1, "Doc B must be ranked 1 due to two-query consensus"
    assert doc_map["doc_A"]["rank"] == 2, "Doc A must be ranked 2"
    assert doc_map["doc_C"]["rank"] == 3, "Doc C must be ranked 3"

    assert math.isclose(doc_map["doc_B"]["rrf_score"], expected_b, rel_tol=1e-5), \
        f"Doc B score mismatch: got {doc_map['doc_B']['rrf_score']}, expected {expected_b}"
    assert math.isclose(doc_map["doc_A"]["rrf_score"], expected_a, rel_tol=1e-5), \
        f"Doc A score mismatch: got {doc_map['doc_A']['rrf_score']}, expected {expected_a}"
    assert math.isclose(doc_map["doc_C"]["rrf_score"], expected_c, rel_tol=1e-5), \
        f"Doc C score mismatch: got {doc_map['doc_C']['rrf_score']}, expected {expected_c}"

    print("  -> RRF mathematical precision confirmed (Doc B ranked 1 with consensus score).")


def test_vector_store():
    """Validates vector store creation, indexing, search, and edge cases."""
    print("\n[Test 2] Validating VectorStore Functionality...")
    store = VectorStore()

    # Empty search test
    res = store.search("test query")
    assert res == [], "Search in empty store must return empty list"

    # Add documents
    store.add_documents([
        {"doc_id": "d1", "text": "Deep learning models use neural networks and backpropagation."},
        {"doc_id": "d2", "text": "Transformers employ self-attention mechanisms and multi-head attention."},
        {"doc_id": "d3", "text": "Reciprocal rank fusion re-ranks documents based on ordinal rank."}
    ])

    assert store.total_documents == 3

    # Search for attention
    results = store.search("attention mechanisms", top_k=2)
    assert len(results) == 2
    assert results[0]["doc_id"] == "d2", "d2 should be top result for 'attention mechanisms'"
    assert results[0]["rank"] == 1
    assert results[0]["score"] > 0.0

    print("  -> VectorStore TF-IDF indexing and cosine similarity verified.")


def test_query_generator():
    """Validates multi-query expansion logic."""
    print("\n[Test 3] Validating MultiQueryGenerator...")
    gen = MultiQueryGenerator()

    query = "What is Transformer self-attention architecture?"
    queries = gen.generate_queries(query, num_queries=4)

    assert len(queries) == 4, f"Expected 4 queries, got {len(queries)}"
    assert queries[0] == query, "Primary query must match original user query exactly"
    # Ensure variations are distinct
    assert len(set(queries)) == 4, "Generated queries should be diverse and distinct"

    print(f"  -> Generated {len(queries)} diverse queries successfully:")
    for idx, q in enumerate(queries, 1):
        print(f"     Q{idx}: {q}")


def test_fastapi_endpoints():
    """Validates all REST API endpoints using TestClient."""
    print("\n[Test 4] Validating FastAPI Endpoints via TestClient...")

    with TestClient(app) as client:
        # 1. Root
        r = client.get("/")
        assert r.status_code == 200
        root_data = r.json()
        assert root_data["author"] == "Mohammad Cheraghi"
        assert root_data["status"] == "online"
        print("  -> GET / passed (Author: Mohammad Cheraghi)")

        # 2. Health
        r = client.get("/health")
        assert r.status_code == 200
        health_data = r.json()
        assert health_data["status"] == "healthy"
        assert health_data["total_indexed_documents"] > 0
        print(f"  -> GET /health passed ({health_data['total_indexed_documents']} indexed documents)")

        # 3. List documents
        r = client.get("/api/documents")
        assert r.status_code == 200
        docs_data = r.json()
        assert docs_data["total"] >= 10
        print(f"  -> GET /api/documents passed (Found {docs_data['total']} documents)")

        # 4. Add custom document
        r = client.post("/api/documents", json={
            "doc_id": "doc_test_custom",
            "title": "Unit Test Document",
            "category": "Testing",
            "text": "This is a custom document about evaluation of RAG systems and semantic retrieval.",
            "metadata": {"author": "Mohammad"}
        })
        assert r.status_code == 201
        print("  -> POST /api/documents passed (Document added & re-indexed)")

        # 5. RAG-Fusion query execution
        r = client.post("/api/rag/query", json={
            "query": "How does Reciprocal Rank Fusion improve retrieval in RAG-Fusion?",
            "num_queries": 4,
            "top_k": 3
        })
        assert r.status_code == 200
        fusion_data = r.json()
        assert fusion_data["mode"] == "rag_fusion"
        assert len(fusion_data["generated_queries"]) == 4
        assert len(fusion_data["selected_context"]) <= 3
        assert "final_answer" in fusion_data
        assert "rrf_score" in fusion_data["selected_context"][0]
        print("  -> POST /api/rag/query passed (RAG-Fusion workflow executed successfully)")

        # 6. RAG comparison execution
        r = client.post("/api/rag/compare", json={
            "query": "Compare word embeddings such as Word2Vec and GloVe with BERT representations",
            "num_queries": 4,
            "top_k": 3
        })
        assert r.status_code == 200
        comp_data = r.json()
        assert "standard_rag" in comp_data
        assert "rag_fusion" in comp_data
        assert "comparison_metrics" in comp_data
        assert "summary_analysis" in comp_data
        print(f"  -> POST /api/rag/compare passed (Jaccard similarity: {comp_data['comparison_metrics']['jaccard_similarity']})")

        # 7. Reset data
        r = client.post("/api/reset-data")
        assert r.status_code == 200
        reset_data = r.json()
        assert reset_data["total_documents"] == 12
        print(f"  -> POST /api/reset-data passed ({reset_data['total_documents']} docs restored)")


def test_ui_and_runtime_config():
    """Validates the /ui endpoint and per-request runtime/LLM configuration."""
    print("\n[Test 5] Validating /ui endpoint & runtime config...")

    with TestClient(app) as client:
        # 1. UI page served as HTML
        r = client.get("/ui")
        assert r.status_code == 200
        assert "text/html" in r.headers.get("content-type", "")
        assert "RAG Fusion Studio" in r.text
        print("  -> GET /ui passed (single-page GUI served)")

        # 2. Builtin (offline) mode is selected and reported back
        r = client.post("/api/rag/query", json={
            "query": "What is Reciprocal Rank Fusion?",
            "num_queries": 3,
            "top_k": 2,
            "mode": "builtin"
        })
        assert r.status_code == 200
        metrics = r.json()["metrics"]
        assert metrics["provider"] == "builtin"
        assert metrics["llm_used"] is False
        print("  -> builtin mode passed (offline query generation)")

        # 3. OpenAI mode without an API key falls back gracefully (no network call)
        r = client.post("/api/rag/query", json={
            "query": "What is multi-head attention?",
            "num_queries": 3,
            "top_k": 2,
            "mode": "openai",
            "openai_model": "gpt-4o-mini"
        })
        assert r.status_code == 200
        metrics = r.json()["metrics"]
        assert metrics["provider"] == "openai"
        assert metrics["llm_used"] is False
        print("  -> openai (no key) fallback passed (offline query generation)")

        # 4. Restore sample state
        client.post("/api/reset-data")


def test_file_import():
    """Validates the file-import endpoint (JSON array, plain text, CSV, errors)."""
    print("\n[Test 6] Validating file import endpoint...")

    with TestClient(app) as client:
        # 1. JSON array -> multiple documents
        r = client.post("/api/documents/import", json={"files": [
            {"filename": "notes.json", "content": json.dumps([
                {"doc_id": "j1", "title": "J Doc 1", "text": "JSON document one about transformers."},
                {"doc_id": "j2", "title": "J Doc 2", "text": "JSON document two about attention."}
            ])}
        ]})
        assert r.status_code == 201
        data = r.json()
        assert data["results"][0]["documents_added"] == 2
        assert "j1" in data["results"][0]["doc_ids"]
        print("  -> JSON array import passed (2 documents)")

        # 2. Plain text file -> single document (doc_id derived from filename)
        r = client.post("/api/documents/import", json={"files": [
            {"filename": "My Notes.txt", "content": "RNNs process sequences with recurrence."}
        ]})
        assert r.status_code == 201
        res = r.json()["results"][0]
        assert res["documents_added"] == 1
        assert res["doc_ids"] == ["my_notes"]
        print("  -> .txt import passed (derived doc_id 'my_notes')")

        # 3. CSV -> one document per row
        r = client.post("/api/documents/import", json={"files": [
            {"filename": "docs.csv", "content": "title,text\nFirst,hello world about NLP\nSecond,another document"}
        ]})
        assert r.status_code == 201
        assert r.json()["results"][0]["documents_added"] == 2
        print("  -> .csv import passed (2 rows)")

        # 4. Invalid JSON -> per-file error (still 201, partial-success model)
        r = client.post("/api/documents/import", json={"files": [
            {"filename": "bad.json", "content": "{not valid json"}
        ]})
        assert r.status_code == 201
        assert "error" in r.json()["results"][0]
        print("  -> invalid JSON reported as per-file error")

        # 5. Empty file -> per-file error
        r = client.post("/api/documents/import", json={"files": [
            {"filename": "empty.txt", "content": ""}
        ]})
        assert r.status_code == 201
        assert "error" in r.json()["results"][0]
        print("  -> empty file reported as per-file error")

        # Restore sample state
        client.post("/api/reset-data")


def test_ollama_models_proxy():
    """Validates /api/ollama/models (success + unreachable) via mocked urllib."""
    print("\n[Test 7] Validating /api/ollama/models proxy...")
    from unittest.mock import patch
    import urllib.error

    class _FakeResp:
        def __init__(self, payload):
            self._data = payload

        def read(self):
            return self._data

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    with TestClient(app) as client:
        # Success: models are listed and sorted
        ok_body = json.dumps({"models": [{"name": "mistral"}, {"name": "llama3.2"}]}).encode("utf-8")
        with patch("urllib.request.urlopen", return_value=_FakeResp(ok_body)):
            r = client.get("/api/ollama/models", params={"host": "http://localhost:11434"})
            assert r.status_code == 200
            assert r.json()["models"] == ["llama3.2", "mistral"]
        print("  -> /api/ollama/models success path passed (models listed)")

        # Unreachable: 502 with a clear detail
        with patch("urllib.request.urlopen", side_effect=urllib.error.URLError("connection refused")):
            r = client.get("/api/ollama/models", params={"host": "http://localhost:9999"})
            assert r.status_code == 502
            assert "Ollama unreachable" in r.json()["detail"]
        print("  -> /api/ollama/models unreachable path passed (502)")

        client.post("/api/reset-data")


def test_ollama_generation_robustness():
    """Validates _generate_ollama payload, <think> stripping, and last_error surfacing."""
    print("\n[Test 8] Validating Ollama query generation robustness...")
    import urllib.error
    from unittest.mock import patch
    from core.query_generator import MultiQueryGenerator

    class _FakeResp:
        def __init__(self, payload):
            self._data = payload

        def read(self):
            return self._data

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    # 1. Payload includes think=False + options; <think> block is stripped
    captured = {}

    def _ok_urlopen(req, timeout=None):
        captured["payload"] = json.loads(req.data.decode("utf-8"))
        return _FakeResp(json.dumps({"response": '<think>hidden</think>["angle one", "angle two"]'}).encode("utf-8"))

    gen = MultiQueryGenerator(provider="ollama", ollama_model="qwen3.5:9b")
    with patch("urllib.request.urlopen", side_effect=_ok_urlopen):
        res = gen._generate_ollama("What is RRF?", 3)
        assert res == ["angle one", "angle two"], res
    assert captured["payload"]["think"] is False
    assert captured["payload"]["options"] == {"temperature": 0.4, "num_predict": 256}
    assert gen.last_error is None
    print("  -> think=False + options sent; <think> block stripped")

    # 2. Connection error -> last_error
    gen = MultiQueryGenerator(provider="ollama", ollama_model="qwen3.5:9b")
    with patch("urllib.request.urlopen", side_effect=urllib.error.URLError("connection refused")):
        assert gen._generate_ollama("What is RRF?", 3) == []
    assert gen.last_error and "connection error" in gen.last_error
    print("  -> connection error surfaced: " + gen.last_error)

    # 3. Non-JSON output -> last_error
    gen = MultiQueryGenerator(provider="ollama", ollama_model="qwen3.5:9b")
    with patch("urllib.request.urlopen", return_value=_FakeResp(json.dumps({"response": "not json"}).encode("utf-8"))):
        assert gen._generate_ollama("What is RRF?", 3) == []
    assert gen.last_error and "non-JSON" in gen.last_error
    print("  -> non-JSON output surfaced: " + gen.last_error)


if __name__ == "__main__":
    print("=" * 65)
    print("Starting Comprehensive RAG-Fusion Test Suite")
    print("Student: Mohammad Cheraghi (Daneshju: Mohammad Cheraghi)")
    print("=" * 65)

    test_rrf_mathematical_precision()
    test_vector_store()
    test_query_generator()
    test_fastapi_endpoints()
    test_ui_and_runtime_config()
    test_file_import()
    test_ollama_models_proxy()
    test_ollama_generation_robustness()

    print("\n" + "=" * 65)
    print("ALL TESTS PASSED WITH 100% SUCCESS!")
    print("=" * 65)
