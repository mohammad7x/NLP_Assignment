"""
In-Memory Vector Store with TF-IDF Vectorization and Cosine Similarity.
Designed for RAG-Fusion Pipeline (NLP Final Project - Mohammad Cheraghi).
"""

import json
import threading
from typing import List, Dict, Any, Optional
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class VectorStore:
    """
    Thread-safe in-memory vector store utilizing Scikit-Learn TF-IDF vectorizer
    and cosine similarity for passage retrieval.
    """

    def __init__(self, use_sublinear_tf: bool = True):
        self.lock = threading.Lock()
        self.documents: Dict[str, Dict[str, Any]] = {}
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words='english',
            sublinear_tf=use_sublinear_tf,
            ngram_range=(1, 2)
        )
        self.tfidf_matrix = None
        self.doc_ids_order: List[str] = []
        self._is_indexed = False

    def add_document(self, doc_id: str, text: str, metadata: Optional[Dict[str, Any]] = None) -> None:
        """Add or update a single document in the store and trigger re-indexing."""
        with self.lock:
            self.documents[doc_id] = {
                "doc_id": doc_id,
                "text": text,
                "metadata": metadata or {}
            }
            self._reindex_unlocked()

    def add_documents(self, docs_list: List[Dict[str, Any]]) -> None:
        """Batch add documents to the store."""
        with self.lock:
            for item in docs_list:
                doc_id = str(item.get("doc_id", f"doc_{len(self.documents) + 1}"))
                text = item.get("text", "")
                metadata = item.get("metadata", {})
                if "title" in item:
                    metadata["title"] = item["title"]
                if "category" in item:
                    metadata["category"] = item["category"]
                self.documents[doc_id] = {
                    "doc_id": doc_id,
                    "text": text,
                    "metadata": metadata
                }
            self._reindex_unlocked()

    def _reindex_unlocked(self) -> None:
        """Internal helper to fit TF-IDF matrix on all active documents."""
        self.doc_ids_order = list(self.documents.keys())
        if not self.doc_ids_order:
            self.tfidf_matrix = None
            self._is_indexed = False
            return

        corpus = [
            f"{self.documents[d].get('metadata', {}).get('title', '')} {self.documents[d]['text']}"
            for d in self.doc_ids_order
        ]

        try:
            self.tfidf_matrix = self.vectorizer.fit_transform(corpus)
            self._is_indexed = True
        except ValueError:
            # When corpus has empty vocabulary or only stop words
            self.tfidf_matrix = None
            self._is_indexed = False

    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Search for top_k documents most similar to the query.
        Returns list of dicts with doc_id, text, metadata, score, rank (1-based).
        """
        with self.lock:
            if not self._is_indexed or self.tfidf_matrix is None or not self.doc_ids_order:
                return []

            query = (query or "").strip()
            if not query:
                return []

            try:
                query_vec = self.vectorizer.transform([query])
            except Exception:
                return []

            # Compute cosine similarity: shape (1, num_docs)
            sim_scores = cosine_similarity(query_vec, self.tfidf_matrix).flatten()

            # Rank documents in descending order of similarity
            sorted_indices = np.argsort(sim_scores)[::-1]

            results: List[Dict[str, Any]] = []
            actual_k = min(top_k, len(self.doc_ids_order))

            for rank_idx, idx in enumerate(sorted_indices[:actual_k], start=1):
                doc_id = self.doc_ids_order[idx]
                doc_item = self.documents[doc_id]
                score = float(sim_scores[idx])

                results.append({
                    "doc_id": doc_id,
                    "text": doc_item["text"],
                    "metadata": doc_item["metadata"],
                    "score": round(score, 5),
                    "rank": rank_idx
                })

            return results

    def get_document(self, doc_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve a document by ID."""
        with self.lock:
            return self.documents.get(doc_id)

    def get_all_documents(self) -> List[Dict[str, Any]]:
        """Retrieve all indexed documents."""
        with self.lock:
            return list(self.documents.values())

    def clear(self) -> None:
        """Clear all indexed documents."""
        with self.lock:
            self.documents.clear()
            self.doc_ids_order.clear()
            self.tfidf_matrix = None
            self._is_indexed = False

    def load_from_json(self, filepath: str) -> int:
        """Load documents from a JSON file and re-index."""
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            self.add_documents(data)
            return len(data)
        elif isinstance(data, dict):
            docs = list(data.values()) if "documents" not in data else data["documents"]
            self.add_documents(docs)
            return len(docs)
        return 0

    def dump_to_json(self, filepath: str) -> None:
        """Dump all documents to a JSON file."""
        with self.lock:
            docs = list(self.documents.values())
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(docs, f, indent=2, ensure_ascii=False)

    @property
    def total_documents(self) -> int:
        with self.lock:
            return len(self.documents)
