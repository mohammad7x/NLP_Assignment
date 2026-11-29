"""
Multi-Query Generator for RAG-Fusion.
Generates diverse query perspectives using either:
1. Configured LLM provider (Ollama, OpenAI, or Gemini)
2. Built-in zero-dependency linguistic & aspect expansion engine (Default / Offline)
"""

import os
import re
import json
from typing import List, Optional
import urllib.request
import urllib.error


# Common English stopwords to isolate topical keywords
STOPWORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and", "any", "are",
    "aren't", "as", "at", "be", "because", "been", "before", "being", "below", "between", "both",
    "but", "by", "can", "can't", "cannot", "could", "couldn't", "did", "didn't", "do", "does",
    "doesn't", "doing", "don't", "down", "during", "each", "few", "for", "from", "further", "had",
    "hadn't", "has", "hasn't", "have", "haven't", "having", "he", "her", "here", "hers", "herself",
    "him", "himself", "his", "how", "i", "if", "in", "into", "is", "isn't", "it", "its", "itself",
    "let's", "me", "more", "most", "mustn't", "my", "myself", "no", "nor", "not", "of", "off",
    "on", "once", "only", "or", "other", "ought", "our", "ours", "ourselves", "out", "over", "own",
    "same", "shan't", "she", "should", "shouldn't", "so", "some", "such", "than", "that", "the",
    "their", "theirs", "them", "themselves", "then", "there", "these", "they", "this", "those",
    "through", "to", "too", "under", "until", "up", "very", "was", "wasn't", "we", "were", "weren't",
    "what", "when", "where", "which", "while", "who", "whom", "why", "with", "won't", "would",
    "wouldn't", "you", "your", "yours", "yourself", "yourselves", "tell", "explain", "describe",
    "give", "show", "please"
}

# Domain semantic expansions for NLP & Information Retrieval
DOMAIN_EXPANSIONS = {
    "rag": "retrieval augmented generation dense vector search external knowledge",
    "fusion": "rag-fusion multi-query generation reciprocal rank fusion rrf",
    "rrf": "reciprocal rank fusion algorithm formula k=60 ranking smoothing constant",
    "transformer": "encoder decoder multi-head self-attention feed-forward architecture",
    "attention": "scaled dot-product attention queries keys values softmax projection",
    "bert": "bidirectional encoder representations masked language model pre-training",
    "embedding": "dense vector representations word2vec glove fasttext continuous space",
    "embeddings": "dense vector representations word2vec glove fasttext continuous space",
    "vector": "vector database approximate nearest neighbor hnsw ivf cosine similarity",
    "hallucination": "mitigation factual grounding citation attribution verification",
    "metrics": "evaluation precision recall mrr ndcg context relevance faithfulness",
    "tuning": "supervised fine-tuning lora peft model adaptation vs rag",
    "prompt": "prompt engineering few-shot chain-of-thought query expansion zero-shot"
}


class MultiQueryGenerator:
    """
    Generates multiple diversified query variations from a single user input
    to retrieve documents from distinct angles as required by RAG-Fusion.
    """

    def __init__(
        self,
        provider: str = "builtin",
        ollama_url: str = "http://localhost:11434/api/generate",
        ollama_model: str = "llama3:latest",
        openai_api_key: Optional[str] = None,
        openai_model: str = "gpt-4o-mini"
    ):
        self.provider = provider.lower()
        self.ollama_url = ollama_url
        self.ollama_model = ollama_model
        self.openai_api_key = openai_api_key or os.getenv("OPENAI_API_KEY")
        self.openai_model = openai_model
        # Tracks whether the configured external LLM actually produced queries
        # on the most recent generate_queries() call (for graceful fallback UI).
        self.last_llm_used = False
        # Human-readable reason when the external LLM failed (timeout, refused,
        # empty/unparseable output); None when there was no failure.
        self.last_error: Optional[str] = None

    def generate_queries(self, query: str, num_queries: int = 4) -> List[str]:
        """
        Generate num_queries diverse search queries.
        Always guarantees the original query is preserved as the primary query.
        """
        cleaned_query = (query or "").strip()
        if not cleaned_query:
            return []

        # Attempt LLM generation if configured
        generated: List[str] = []
        self.last_llm_used = False
        self.last_error = None
        if self.provider == "ollama":
            generated = self._generate_ollama(cleaned_query, num_queries)
            self.last_llm_used = bool(generated)
        elif self.provider == "openai" and self.openai_api_key:
            generated = self._generate_openai(cleaned_query, num_queries)
            self.last_llm_used = bool(generated)

        # Fallback to built-in generator if LLM was empty or failed
        if len(generated) < num_queries:
            builtin_queries = self._generate_builtin(cleaned_query, num_queries)
            for q in builtin_queries:
                if q not in generated and q.lower() != cleaned_query.lower():
                    generated.append(q)

        # Ensure original query is always the very first element
        final_queries = [cleaned_query]
        for q in generated:
            if q.lower() != cleaned_query.lower() and q not in final_queries:
                final_queries.append(q)
            if len(final_queries) >= num_queries:
                break

        return final_queries[:num_queries]

    def _extract_keywords(self, query: str) -> List[str]:
        """Extract meaningful non-stopword tokens from query."""
        tokens = re.findall(r'\b[a-zA-Z0-9_\-]+\b', query.lower())
        keywords = [t for t in tokens if t not in STOPWORDS and len(t) > 2]
        return keywords if keywords else tokens

    def _generate_builtin(self, query: str, num_queries: int) -> List[str]:
        """
        High quality rule-based multi-angle query synthesizer.
        Deconstructs query into:
        1. Definitional & fundamental perspective
        2. Architectural & mechanism perspective
        3. Comparative & analytical perspective
        4. Practical application & advantage perspective
        5. Domain specific synonym enrichment
        """
        keywords = self._extract_keywords(query)
        kw_str = " ".join(keywords) if keywords else query

        # Find domain expansions
        expansion_terms = []
        for kw in keywords:
            for term, expansion in DOMAIN_EXPANSIONS.items():
                if term in kw and expansion not in expansion_terms:
                    expansion_terms.append(expansion)

        expansion_str = " ".join(expansion_terms[:2]) if expansion_terms else ""

        perspectives = []

        # Perspective 1: Architecture & Mechanisms
        if expansion_str:
            perspectives.append(f"{kw_str} {expansion_str}")
        else:
            perspectives.append(f"architecture inner workings and mechanism of {kw_str}")

        # Perspective 2: Core Definition and Principles
        perspectives.append(f"definition fundamentals and core principles of {kw_str}")

        # Perspective 3: Comparison, Trade-offs and Distinctions
        perspectives.append(f"comparison limitations trade-offs and key differences in {kw_str}")

        # Perspective 4: Practical Applications and Benefits
        perspectives.append(f"practical applications implementation and advantages of {kw_str}")

        # Perspective 5: Mathematical formulation or technical details
        perspectives.append(f"mathematical formulation algorithm properties and metrics for {kw_str}")

        return perspectives

    def _generate_ollama(self, query: str, num_queries: int) -> List[str]:
        """Query local Ollama instance if available.

        Uses a long timeout so 9B-20B local models have time to load into VRAM
        on the first request, disables slow thinking blocks for reasoning
        models, and limits generation so responses return fast and cleanly.
        """
        prompt = (
            f"Generate exactly {num_queries - 1} diverse search queries from different perspectives "
            f"for retrieving information about: '{query}'. Return ONLY a JSON list of strings, nothing else."
        )
        payload = json.dumps({
            "model": self.ollama_model,
            "prompt": prompt,
            "stream": False,
            "format": "json",
            "think": False,
            "options": {"temperature": 0.4, "num_predict": 256}
        }).encode("utf-8")

        req = urllib.request.Request(
            self.ollama_url,
            data=payload,
            headers={"Content-Type": "application/json"}
        )

        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.URLError as e:
            self.last_error = f"Ollama connection error: {e.reason}"
            return []
        except Exception as e:
            self.last_error = f"Ollama request failed: {type(e).__name__}: {e}"
            return []

        # Strip any accidental <think>...</think> blocks before parsing
        text_resp = data.get("response", "")
        text_resp = re.sub(r"<think>.*?</think>", "", text_resp, flags=re.DOTALL).strip()

        try:
            parsed = json.loads(text_resp)
        except Exception:
            self.last_error = f"Ollama returned non-JSON output from model '{self.ollama_model}'"
            return []

        if isinstance(parsed, list):
            result = [str(x).strip() for x in parsed if str(x).strip()]
        elif isinstance(parsed, dict) and "queries" in parsed:
            result = [str(x).strip() for x in parsed["queries"] if str(x).strip()]
        else:
            result = []

        if not result:
            self.last_error = f"Ollama returned empty or unparseable output from model '{self.ollama_model}'"
        return result

    def _generate_openai(self, query: str, num_queries: int) -> List[str]:
        """Query OpenAI API if API key is provided."""
        url = "https://api.openai.com/v1/chat/completions"
        payload = json.dumps({
            "model": self.openai_model,
            "messages": [
                {
                    "role": "system",
                    "content": "You are a search query reformulation assistant for RAG-Fusion. Output a JSON list of query strings."
                },
                {
                    "role": "user",
                    "content": f"Generate {num_queries - 1} diverse search queries covering different aspects of: '{query}'"
                }
            ],
            "temperature": 0.7
        }).encode("utf-8")

        req = urllib.request.Request(
            url,
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.openai_api_key}"
            }
        )

        try:
            with urllib.request.urlopen(req, timeout=3.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.URLError as e:
            self.last_error = f"OpenAI connection error: {e.reason}"
            return []
        except Exception as e:
            self.last_error = f"OpenAI request failed: {type(e).__name__}: {e}"
            return []

        content = data["choices"][0]["message"]["content"]
        content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()

        try:
            parsed = json.loads(content)
        except Exception:
            self.last_error = f"OpenAI returned non-JSON output from model '{self.openai_model}'"
            return []

        if isinstance(parsed, list):
            result = [str(x).strip() for x in parsed if str(x).strip()]
        else:
            result = []

        if not result:
            self.last_error = f"OpenAI returned empty or unparseable output from model '{self.openai_model}'"
        return result
