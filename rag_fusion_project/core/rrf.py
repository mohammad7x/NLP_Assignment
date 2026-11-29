r"""
Reciprocal Rank Fusion (RRF) Implementation.
Reference:
- Cormack, Clarke, and Buettcher (SIGIR 2009): 'Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods'
- Zackary Rackauckas (arXiv:2402.03367, 2024): 'RAG-Fusion: a New Take on Retrieval-Augmented Generation'

Formula:
    RRF_score(d \in D) = \sum_{q \in Q} \frac{1}{k + r(d, q)}
where:
    - Q: Set of generated queries
    - r(d, q): 1-based ordinal rank of document d for query q
    - k: Smoothing constant (default k = 60)
"""

from typing import Dict, List, Any


def reciprocal_rank_fusion(
    query_results: Dict[str, List[Dict[str, Any]]],
    k: int = 60
) -> List[Dict[str, Any]]:
    """
    Applies Reciprocal Rank Fusion over multiple ranked retrieval lists.

    Args:
        query_results: Mapping of {query_string: [list of retrieved doc dicts]}
                       Each doc dict should contain at least 'doc_id', 'text', and optionally 'metadata'.
                       The position in the list or 'rank' key defines the ordinal rank (1-based).
        k: Smoothing constant parameter, default 60 (standard established by Cormack et al.).

    Returns:
        List of fused document dictionaries, sorted descending by rrf_score.
        Each dictionary contains:
            - doc_id: Document identifier
            - text: Document content
            - metadata: Document metadata dict
            - rrf_score: Combined RRF score (rounded to 6 decimal places)
            - rank: New 1-based consolidated rank
            - contributing_queries: List of queries that retrieved this document
            - individual_ranks: Dict mapping query -> rank in that retrieval list
    """
    if not query_results:
        return []

    # Map to store aggregated document scores and tracking information
    # doc_id -> {score, text, metadata, contributing_queries, individual_ranks}
    fused_docs: Dict[str, Dict[str, Any]] = {}

    for query, docs in query_results.items():
        if not docs:
            continue

        for idx, doc in enumerate(docs):
            doc_id = doc.get("doc_id")
            if not doc_id:
                continue

            # Determine 1-based rank: use doc['rank'] if present and >= 1, otherwise list index + 1
            rank = doc.get("rank")
            if rank is None or not isinstance(rank, int) or rank < 1:
                rank = idx + 1

            # Reciprocal rank increment
            rr_increment = 1.0 / (k + rank)

            if doc_id not in fused_docs:
                fused_docs[doc_id] = {
                    "doc_id": doc_id,
                    "text": doc.get("text", ""),
                    "metadata": doc.get("metadata", {}),
                    "rrf_score": 0.0,
                    "contributing_queries": [],
                    "individual_ranks": {}
                }

            fused_docs[doc_id]["rrf_score"] += rr_increment
            fused_docs[doc_id]["contributing_queries"].append(query)
            fused_docs[doc_id]["individual_ranks"][query] = rank

    if not fused_docs:
        return []

    # Sort documents descending by rrf_score (secondary sort by number of contributing queries)
    sorted_docs = sorted(
        fused_docs.values(),
        key=lambda d: (d["rrf_score"], len(d["contributing_queries"])),
        reverse=True
    )

    # Assign final fused 1-based ranks
    for final_rank, doc in enumerate(sorted_docs, start=1):
        doc["rank"] = final_rank
        doc["rrf_score"] = round(doc["rrf_score"], 6)

    return sorted_docs


def format_rrf_breakdown(doc: Dict[str, Any], k: int = 60) -> str:
    """
    Generate human-readable mathematical breakdown of the RRF score for a document.
    """
    doc_id = doc.get("doc_id", "unknown")
    ranks = doc.get("individual_ranks", {})
    if not ranks:
        return f"{doc_id}: RRF = 0.0"

    parts = [f"1/({k} + {r})" for r in ranks.values()]
    calc_str = " + ".join(parts)
    return f"Doc '{doc_id}' -> RRF({k}) = {calc_str} = {doc.get('rrf_score', 0.0):.6f} (from {len(ranks)} queries)"
