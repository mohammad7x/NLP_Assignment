"""
RAG-Fusion Pipeline Implementation.
Combines:
  1. MultiQueryGenerator: Expands user query into diverse angles
  2. VectorStore: Retrieves top candidate documents for every query variation
  3. Reciprocal Rank Fusion (RRF): Blends disparate ranked lists into a robust consensus ranking
  4. Context Selection & Answer Synthesis: Produces grounded response with citations
"""

import json
from typing import Dict, List, Any, Optional
from core.vector_store import VectorStore
from core.query_generator import MultiQueryGenerator
from core.rrf import reciprocal_rank_fusion, format_rrf_breakdown


class RAGFusionPipeline:
    """
    Complete end-to-end RAG-Fusion pipeline with side-by-side Standard RAG comparison.
    """

    def __init__(
        self,
        vector_store: VectorStore,
        query_generator: Optional[MultiQueryGenerator] = None,
        rrf_k: int = 60
    ):
        self.vector_store = vector_store
        self.query_generator = query_generator or MultiQueryGenerator()
        self.rrf_k = rrf_k

    def run_rag_fusion(
        self,
        query: str,
        num_queries: int = 4,
        top_k: int = 3,
        retrieval_limit_per_query: int = 5,
        query_generator: Optional[MultiQueryGenerator] = None
    ) -> Dict[str, Any]:
        """
        Execute full RAG-Fusion workflow:
          Step 1: Multi-query generation
          Step 2: Multi-query vector retrieval
          Step 3: Reciprocal Rank Fusion (RRF)
          Step 4: Top-K context selection
          Step 5: Grounded answer synthesis with citations
        """
        query = (query or "").strip()
        if not query:
            return {"error": "Empty query provided"}

        # Step 1: Query generation
        gen = query_generator or self.query_generator
        generated_queries = gen.generate_queries(query, num_queries=num_queries)

        # Step 2: Multi-retrieval
        retrievals_per_query: Dict[str, List[Dict[str, Any]]] = {}
        all_retrieved_ids = set()

        for q in generated_queries:
            results = self.vector_store.search(q, top_k=retrieval_limit_per_query)
            retrievals_per_query[q] = results
            for r in results:
                all_retrieved_ids.add(r["doc_id"])

        # Step 3: Reciprocal Rank Fusion
        fused_ranking = reciprocal_rank_fusion(retrievals_per_query, k=self.rrf_k)

        # Step 4: Top-K context selection
        selected_context = fused_ranking[:top_k]

        # Format context text with citations
        formatted_context_blocks = []
        for doc in selected_context:
            title = doc.get("metadata", {}).get("title", doc["doc_id"])
            formatted_context_blocks.append(
                f"[{doc['doc_id']}] {title}\n"
                f"Content: {doc['text']}\n"
                f"RRF Score: {doc['rrf_score']} | Contributing Queries: {len(doc['contributing_queries'])}"
            )
        synthesized_context = "\n\n".join(formatted_context_blocks)

        # Step 5: Answer synthesis
        final_answer = self._synthesize_answer(query, selected_context)

        return {
            "mode": "rag_fusion",
            "original_query": query,
            "generated_queries": generated_queries,
            "retrievals_per_query": retrievals_per_query,
            "fused_ranking": fused_ranking,
            "selected_context": selected_context,
            "synthesized_context": synthesized_context,
            "final_answer": final_answer,
            "metrics": {
                "num_generated_queries": len(generated_queries),
                "total_unique_docs_retrieved": len(all_retrieved_ids),
                "selected_context_count": len(selected_context),
                "rrf_k": self.rrf_k,
                "provider": gen.provider,
                "llm_used": getattr(gen, "last_llm_used", False),
                "llm_error": getattr(gen, "last_error", None)
            }
        }

    def run_standard_rag(
        self,
        query: str,
        top_k: int = 3
    ) -> Dict[str, Any]:
        """
        Execute traditional Naive RAG (single query -> single retrieval -> synthesis).
        Serves as the baseline for performance and coverage comparison.
        """
        query = (query or "").strip()
        if not query:
            return {"error": "Empty query provided"}

        retrieved_docs = self.vector_store.search(query, top_k=top_k)

        formatted_context_blocks = []
        for doc in retrieved_docs:
            title = doc.get("metadata", {}).get("title", doc["doc_id"])
            formatted_context_blocks.append(
                f"[{doc['doc_id']}] {title} (Cosine Sim: {doc['score']})\n"
                f"Content: {doc['text']}"
            )
        synthesized_context = "\n\n".join(formatted_context_blocks)

        final_answer = self._synthesize_answer(query, retrieved_docs, mode="standard")

        return {
            "mode": "standard_rag",
            "query": query,
            "retrieved_documents": retrieved_docs,
            "selected_context": retrieved_docs,
            "synthesized_context": synthesized_context,
            "final_answer": final_answer,
            "metrics": {
                "num_queries_used": 1,
                "retrieved_count": len(retrieved_docs)
            }
        }

    def compare(
        self,
        query: str,
        num_queries: int = 4,
        top_k: int = 3,
        query_generator: Optional[MultiQueryGenerator] = None
    ) -> Dict[str, Any]:
        """
        Run both Standard RAG and RAG-Fusion side-by-side to highlight coverage,
        multi-perspective discovery, and ranking differences.
        """
        standard_res = self.run_standard_rag(query, top_k=top_k)
        fusion_res = self.run_rag_fusion(
            query,
            num_queries=num_queries,
            top_k=top_k,
            query_generator=query_generator
        )

        std_ids = [d["doc_id"] for d in standard_res.get("retrieved_documents", [])]
        fusion_ids = [d["doc_id"] for d in fusion_res.get("selected_context", [])]

        intersection = set(std_ids).intersection(set(fusion_ids))
        union = set(std_ids).union(set(fusion_ids))
        jaccard = round(len(intersection) / len(union), 3) if union else 0.0

        novel_in_fusion = [d_id for d_id in fusion_ids if d_id not in std_ids]
        missed_by_fusion = [d_id for d_id in std_ids if d_id not in fusion_ids]

        # Detailed breakdown of why RRF preferred the fused documents
        rrf_explanations = [
            format_rrf_breakdown(doc, k=self.rrf_k)
            for doc in fusion_res.get("selected_context", [])
        ]

        analysis = (
            f"Comparison Summary for Query: '{query}'\n"
            f"- Standard RAG retrieved {len(std_ids)} documents: {std_ids}\n"
            f"- RAG-Fusion evaluated {len(fusion_res['generated_queries'])} query angles, "
            f"surfacing {len(fusion_ids)} consolidated documents: {fusion_ids}\n"
            f"- Jaccard Similarity between selections: {jaccard * 100:.1f}%\n"
        )
        if novel_in_fusion:
            analysis += (
                f"- RAG-Fusion successfully surfaced {len(novel_in_fusion)} complementary document(s) "
                f"missed by standard vector search: {novel_in_fusion}. "
                f"These documents were discovered via multi-angle query expansions and boosted by RRF consensus."
            )
        else:
            analysis += "- Both pipelines selected the same top documents, but RAG-Fusion provided reciprocal rank consensus."

        return {
            "query": query,
            "standard_rag": standard_res,
            "rag_fusion": fusion_res,
            "comparison_metrics": {
                "standard_doc_ids": std_ids,
                "fusion_doc_ids": fusion_ids,
                "shared_doc_ids": list(intersection),
                "novel_in_fusion": novel_in_fusion,
                "missed_by_fusion": missed_by_fusion,
                "jaccard_similarity": jaccard
            },
            "rrf_explanations": rrf_explanations,
            "summary_analysis": analysis
        }

    def _synthesize_answer(
        self,
        query: str,
        docs: List[Dict[str, Any]],
        mode: str = "rag_fusion"
    ) -> str:
        """
        Synthesize a grounded answer using the provided document chunks.
        Attributes key facts to specific [Doc ID] citations.
        """
        if not docs:
            return "No relevant documents were retrieved from the knowledge base to answer this query."

        citations = []
        fact_bullet_points = []

        for doc in docs:
            doc_id = doc.get("doc_id", "Unknown")
            title = doc.get("metadata", {}).get("title", doc_id)
            text = doc.get("text", "")
            citations.append(f"[{doc_id}] ({title})")

            # Extract first 1-2 salient sentences for grounded synthesis
            sentences = [s.strip() for s in text.split(". ") if s.strip()]
            for s in sentences[:2]:
                clean_s = s if s.endswith(".") else f"{s}."
                fact_bullet_points.append(f"- {clean_s} [{doc_id}]")

        header = "### Synthesized Answer (RAG-Fusion Grounded)" if mode == "rag_fusion" else "### Synthesized Answer (Standard RAG)"
        answer_parts = [
            header,
            f"**Query**: {query}\n",
            "**Key Findings & Evidence**:",
            "\n".join(fact_bullet_points[:5]),
            "\n**Attributed Sources**:",
            ", ".join(citations)
        ]

        if mode == "rag_fusion":
            answer_parts.append(
                "\n**RAG-Fusion Rationale**:\n"
                "The documents above achieved the highest Reciprocal Rank Fusion consensus scores across "
                "multiple query reformulations, filtering out single-vector outliers and capturing complementary "
                "sub-topics (mechanisms, definitions, and applications)."
            )

        return "\n\n".join(answer_parts)
