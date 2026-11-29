"""
RAG-Fusion Core Package.
Student: Mohammad Cheraghi (Daneshju: Mohammad Cheraghi)
NLP Final Project: RAG-Fusion: a New Take on Retrieval-Augmented Generation (arXiv:2402.03367)
"""

from core.vector_store import VectorStore
from core.rrf import reciprocal_rank_fusion, format_rrf_breakdown
from core.query_generator import MultiQueryGenerator
from core.rag_fusion import RAGFusionPipeline

__all__ = [
    "VectorStore",
    "reciprocal_rank_fusion",
    "format_rrf_breakdown",
    "MultiQueryGenerator",
    "RAGFusionPipeline"
]
