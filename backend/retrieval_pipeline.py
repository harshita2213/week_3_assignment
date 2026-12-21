#!/usr/bin/env python3
"""
Retrieval Pipeline for SIGGRAPH 2025 Papers.

Implements hybrid search:
1. Semantic search (embeddings via OpenRouter + Qdrant Cloud)
2. Keyword search (BM25 - runs locally)
3. Reranking (Cohere API - optional)

Usage:
    from retrieval_pipeline import RetrievalPipeline

    pipeline = RetrievalPipeline()
    results = pipeline.retrieve("3D Gaussian Splatting", top_k=5)
"""

import json
import os
import re
import sys
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import requests
from qdrant_client import QdrantClient
from rank_bm25 import BM25Okapi

from dotenv import load_dotenv
load_dotenv()

BASE_DIR = Path(__file__).resolve().parent

# Must match the collection name used in upload_to_qdrant.py / upload_from_npz.py
COLLECTION_NAME = os.getenv("COLLECTION_NAME") or "siggraph2025_papers"

# Words that carry no search signal. Dropped from the keyword index and from
# keyword queries so that "What is 3D Gaussian Splatting?" matches on
# "3d gaussian splatting" rather than on "what" and "is".
STOPWORDS = frozenset(
    """
    a about above after again all also am an and any are as at be because been
    before being below between both but by can could did do does doing down
    during each few for from further had has have having he her here hers him
    his how i if in into is it its itself just me more most my no nor not of
    off on once only or other our ours out over own same she should so some
    such than that the their theirs them then there these they this those
    through to too under until up very was we were what when where which
    while who whom why will with would you your yours
    """.split()
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")

# One entry of a reference list: a year closing a sentence ("... Schröder. 2013.")
# or a bracketed year followed by punctuation ("591, 7849 (2021), 234-239.").
# In-text citations such as "[Wang et al. 2024]" do not match.
_REFERENCE_ENTRY_RE = re.compile(
    r"(?:\b(?:19|20)\d{2}[a-z]?\.(?=\s|$))|(?:\((?:19|20)\d{2}[a-z]?\)[,.])"
)

# Payload fields copied from a chunk into a search result.
_PAYLOAD_FIELDS = (
    "chunk_id", "paper_id", "title", "authors", "text", "chunk_type",
    "chunk_section", "pdf_url", "github_link", "video_link", "acm_url",
    "abstract_url",
)
_LINK_FIELDS = ("pdf_url", "github_link", "video_link", "acm_url", "abstract_url")


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name) or default)
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name) or default)
    except ValueError:
        return default


def is_reference_list(text: str) -> bool:
    """
    True when a chunk is mostly a paper's bibliography.

    Reference lists are dense with paper titles, so they match almost any
    keyword query, yet they say nothing about the paper they belong to.
    About one chunk in six of this dataset is one.
    """
    # Passage chunks start with a "[Paper Title] - Section" heading line.
    if text.startswith("[") and "\n\n" in text:
        text = text.split("\n\n", 1)[1]
    entries = len(_REFERENCE_ENTRY_RE.findall(text))
    words = max(1, len(text.split()))
    return entries >= 3 and entries / words >= 0.015


def _clean_link(value) -> Optional[str]:
    """Return a usable URL, or None for empty / placeholder values."""
    if not isinstance(value, str):
        return None
    value = value.strip()
    if not value or value.lower() in ("none", "null", "nan"):
        return None
    return value


@dataclass
class RetrievalResult:
    """
    Represents a single search result.
    The api_server.py expects these exact fields - do not change!
    """
    chunk_id: str
    paper_id: str
    title: str
    authors: str
    text: str
    score: float
    chunk_type: str = ""
    chunk_section: str = ""
    pdf_url: Optional[str] = None
    github_link: Optional[str] = None
    video_link: Optional[str] = None
    acm_url: Optional[str] = None
    abstract_url: Optional[str] = None


@dataclass
class RetrievalPipelineConfig:
    """Configuration for the retrieval pipeline."""
    qdrant_url: str
    qdrant_api_key: str
    openrouter_api_key: str
    embedding_model: str = "baai/bge-large-en-v1.5"
    chunks_path: str = "./chunks.json"
    semantic_weight: float = 0.7
    bm25_weight: float = 0.3
    use_reranker: bool = True
    cohere_api_key: Optional[str] = None
    # "weighted": weighted sum of min-max normalised scores.
    # "rrf": reciprocal rank fusion (uses ranks only, ignores raw scores).
    fusion_method: str = "weighted"
    rrf_k: int = 60
    # How many candidates each search contributes before fusion.
    candidate_pool: int = 30
    # Upper bound on chunks returned from a single paper, so one long paper
    # cannot fill every slot. 0 disables the cap.
    max_chunks_per_paper: int = 3
    rerank_model: str = "rerank-english-v3.0"
    # Optional text put in front of the query before embedding it.
    query_instruction: str = ""
    # Score multiplier for chunks that are reference lists (1.0 = no penalty).
    reference_penalty: float = 0.5


class OpenRouterEmbedder:
    """
    Generate embeddings using OpenRouter API.
    Used to embed user queries for semantic search.
    """

    def __init__(
        self,
        api_key: str,
        model: str = "baai/bge-large-en-v1.5",
        query_instruction: str = "",
        cache_size: int = 256,
        timeout: float = 30.0,
        max_retries: int = 3,
    ):
        """
        Args:
            api_key: OpenRouter API key
            model: Embedding model to use (must match the model used at upload)
            query_instruction: Optional prefix added to every query
            cache_size: Number of recent query embeddings kept in memory
            timeout: Seconds to wait for the API
            max_retries: Attempts on rate limits and server errors
        """
        self.api_key = api_key
        # OpenRouter model ids are lower-case ("baai/bge-large-en-v1.5").
        self.model = (model or "baai/bge-large-en-v1.5").strip().lower()
        self.base_url = (os.getenv("OPENROUTER_BASE_URL") or "https://openrouter.ai/api/v1").rstrip("/")
        self.query_instruction = query_instruction or ""
        self.timeout = timeout
        self.max_retries = max(1, max_retries)
        self._session = requests.Session()
        self._cache: "OrderedDict[str, np.ndarray]" = OrderedDict()
        self._cache_size = cache_size

    def embed_query(self, text: str) -> np.ndarray:
        """
        Generate embedding for a single query.

        Args:
            text: Query text to embed

        Returns:
            Embedding vector as numpy array
        """
        text = (text or "").strip()
        if not text:
            raise ValueError("Cannot embed an empty query")

        cached = self._cache.get(text)
        if cached is not None:
            self._cache.move_to_end(text)
            return cached

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {"model": self.model, "input": self.query_instruction + text}

        last_error = "no attempt made"
        for attempt in range(self.max_retries):
            try:
                response = self._session.post(
                    f"{self.base_url}/embeddings",
                    headers=headers,
                    json=payload,
                    timeout=self.timeout,
                )
            except requests.RequestException as exc:
                last_error = f"request failed: {exc}"
            else:
                retryable = response.status_code == 429 or response.status_code >= 500
                try:
                    data = response.json()
                except ValueError:
                    data = None

                if response.status_code == 200 and isinstance(data, dict) and data.get("data"):
                    embedding = np.array(data["data"][0]["embedding"], dtype=np.float32)
                    self._cache[text] = embedding
                    if len(self._cache) > self._cache_size:
                        self._cache.popitem(last=False)
                    return embedding

                # OpenRouter can answer 200 with an {"error": ...} body.
                if isinstance(data, dict) and data.get("error"):
                    error = data["error"]
                    message = error.get("message") if isinstance(error, dict) else str(error)
                    last_error = f"HTTP {response.status_code}: {message}"
                    if response.status_code == 200:
                        retryable = True
                else:
                    last_error = f"HTTP {response.status_code}: {response.text[:200]}"

                if not retryable:
                    break

            if attempt < self.max_retries - 1:
                time.sleep(0.5 * (2 ** attempt))

        raise RuntimeError(f"Embedding request failed ({last_error})")


class BM25Index:
    """
    BM25 index for keyword search.
    This runs entirely locally - no API calls needed!
    BM25 is good at finding exact keyword matches that semantic search might miss.
    """

    def __init__(self, chunks: list[dict], weights: Optional[np.ndarray] = None):
        """
        Build BM25 index from chunks.

        Args:
            chunks: List of chunk dictionaries from chunks.json
            weights: Optional per-chunk multiplier applied to the BM25 scores
        """
        self.chunks = chunks
        self.weights = weights
        self.chunk_id_to_idx = {c["chunk_id"]: i for i, c in enumerate(chunks)}
        # BM25Okapi reads the corpus once and keeps its own term counts, so the
        # token lists are streamed rather than stored: a second copy of every
        # token of 11,000 chunks is too much for a small (512 MB) server.
        self.bm25 = BM25Okapi(self._tokenize(self._index_text(c)) for c in chunks)

    @staticmethod
    def _index_text(chunk: dict) -> str:
        """Text that is indexed for a chunk: its title plus its content."""
        return f"{chunk.get('title', '')}\n{chunk.get('text', '')}"

    def _tokenize(self, text: str) -> list[str]:
        """
        Simple tokenization: lowercase and extract alphanumeric words.

        Args:
            text: Text to tokenize

        Returns:
            List of lowercase word tokens
        """
        # Interning makes every chunk share one string object per word.
        return [
            sys.intern(token)
            for token in _TOKEN_RE.findall(text.lower())
            if token not in STOPWORDS
        ]

    def search(self, query: str, top_k: int = 50) -> list[tuple[int, float]]:
        """
        Search for query and return top-k results.

        Args:
            query: Search query string
            top_k: Maximum number of results to return

        Returns:
            List of (chunk_index, score) tuples, sorted by score descending
        """
        tokens = self._tokenize(query)
        if not tokens or top_k <= 0:
            return []

        scores = self.bm25.get_scores(tokens)
        if self.weights is not None:
            scores = scores * self.weights
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [(int(i), float(scores[i])) for i in top_indices if scores[i] > 0]


class RetrievalPipeline:
    """
    Main retrieval pipeline combining semantic search + BM25 + reranking.
    This is what api_server.py uses to find relevant chunks.
    """

    def __init__(self, config: Optional[RetrievalPipelineConfig] = None):
        """
        Initialize all components of the retrieval pipeline.

        Args:
            config: Optional configuration. If None, loads from environment variables.
        """
        if config is None:
            reranker_type = (os.getenv("RERANKER_TYPE") or "cohere").strip().lower()
            use_reranker = (os.getenv("USE_RERANKER") or "true").strip().lower() not in ("false", "0", "no")
            config = RetrievalPipelineConfig(
                qdrant_url=os.getenv("QDRANT_URL"),
                qdrant_api_key=os.getenv("QDRANT_API_KEY"),
                openrouter_api_key=os.getenv("OPENROUTER_API_KEY"),
                embedding_model=os.getenv("EMBEDDING_MODEL") or "baai/bge-large-en-v1.5",
                cohere_api_key=os.getenv("COHERE_API_KEY") or None,
                chunks_path=os.getenv("CHUNKS_PATH") or str(BASE_DIR / "chunks.json"),
                semantic_weight=_env_float("SEMANTIC_WEIGHT", 0.7),
                bm25_weight=_env_float("BM25_WEIGHT", 0.3),
                use_reranker=use_reranker and reranker_type == "cohere",
                fusion_method=(os.getenv("FUSION_METHOD") or "weighted").strip().lower(),
                max_chunks_per_paper=_env_int("MAX_CHUNKS_PER_PAPER", 3),
                rerank_model=os.getenv("COHERE_RERANK_MODEL") or "rerank-english-v3.0",
                query_instruction=os.getenv("EMBEDDING_QUERY_INSTRUCTION") or "",
                reference_penalty=_env_float("REFERENCE_PENALTY", 0.5),
            )

        missing = [
            name
            for name, value in (
                ("QDRANT_URL", config.qdrant_url),
                ("QDRANT_API_KEY", config.qdrant_api_key),
                ("OPENROUTER_API_KEY", config.openrouter_api_key),
            )
            if not value
        ]
        if missing:
            raise ValueError(f"Missing required settings: {', '.join(missing)}")

        self.config = config

        self.qdrant = QdrantClient(
            url=config.qdrant_url,
            api_key=config.qdrant_api_key,
            timeout=30,
        )
        print(f"Connected to Qdrant (collection: {COLLECTION_NAME})")

        self.embedder = OpenRouterEmbedder(
            api_key=config.openrouter_api_key,
            model=config.embedding_model,
            query_instruction=config.query_instruction,
        )

        self.chunks = self._load_chunks(config.chunks_path)
        print(f"Loaded {len(self.chunks)} chunks")

        self.reference_chunk_ids = {
            c["chunk_id"] for c in self.chunks if is_reference_list(c["text"])
        }
        weights = None
        if config.reference_penalty != 1.0 and self.reference_chunk_ids:
            weights = np.array(
                [
                    config.reference_penalty if c["chunk_id"] in self.reference_chunk_ids else 1.0
                    for c in self.chunks
                ],
                dtype=np.float32,
            )

        self.bm25_index = BM25Index(self.chunks, weights=weights)
        print("BM25 index built")

        self._http = requests.Session()

    @staticmethod
    def _load_chunks(path: str) -> list[dict]:
        """Load chunks.json and keep only the fields the pipeline uses."""
        chunks_file = Path(path)
        if not chunks_file.is_absolute() and not chunks_file.exists():
            chunks_file = BASE_DIR / path
        with open(chunks_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        raw_chunks = data["chunks"] if isinstance(data, dict) else data
        del data

        shared: dict[str, str] = {}
        chunks = []
        for raw in raw_chunks:
            chunk = {}
            for name in _PAYLOAD_FIELDS:
                value = raw.get(name)
                if name in _LINK_FIELDS:
                    value = _clean_link(value)
                elif value is None:
                    value = ""
                # Title, authors and links repeat on every chunk of a paper;
                # keep one string object for each distinct value.
                if name != "text" and isinstance(value, str):
                    value = shared.setdefault(value, value)
                chunk[name] = value
            chunks.append(chunk)
        return chunks

    def semantic_search(self, query: str, top_k: int = 30) -> list[dict]:
        """
        Perform semantic search using Qdrant.

        Args:
            query: Search query
            top_k: Number of results to return

        Returns:
            List of result dicts with chunk_id, score, and payload
        """
        query_embedding = self.embedder.embed_query(query)

        results = self.qdrant.query_points(
            collection_name=COLLECTION_NAME,
            query=query_embedding.tolist(),
            limit=top_k,
            with_payload=True,
        ).points

        return [
            {
                "chunk_id": r.payload["chunk_id"],
                "score": float(r.score),
                "payload": r.payload,
            }
            for r in results
        ]

    def bm25_search(self, query: str, top_k: int = 30) -> list[dict]:
        """
        Perform BM25 keyword search.

        Args:
            query: Search query
            top_k: Number of results to return

        Returns:
            List of result dicts with chunk_id, score, and payload
        """
        results = self.bm25_index.search(query, top_k)

        return [
            {
                "chunk_id": self.chunks[idx]["chunk_id"],
                "score": score,
                "payload": self.chunks[idx],
            }
            for idx, score in results
        ]

    @staticmethod
    def _normalize(results: list[dict]) -> None:
        """
        Min-max normalise the scores of one result list into [0, 1].

        Cosine scores of a top-30 list sit in a narrow band (for example
        0.62-0.78) while BM25 scores are unbounded, so both lists are rescaled
        to the same range before they are mixed. A list whose scores are all
        equal gets 1.0 for every entry.
        """
        if not results:
            return
        scores = [r["score"] for r in results]
        low, high = min(scores), max(scores)
        spread = high - low
        for r in results:
            r["normalized_score"] = (r["score"] - low) / spread if spread > 0 else 1.0

    def hybrid_search(self, query: str, semantic_top_k: int = 30, bm25_top_k: int = 30) -> list[dict]:
        """
        Combine semantic and BM25 results.

        With fusion_method "weighted" (default) each list is min-max normalised
        and the two scores are mixed:
            combined = semantic_weight * semantic + bm25_weight * bm25
        With "rrf" the lists are merged by reciprocal rank fusion.

        If the semantic search fails (embedding API or Qdrant unavailable) the
        keyword results are still returned, and the other way round.

        Args:
            query: Search query
            semantic_top_k: Max results from semantic search
            bm25_top_k: Max results from BM25 search

        Returns:
            Combined and sorted list of results
        """
        try:
            semantic_results = self.semantic_search(query, semantic_top_k)
        except Exception as exc:
            print(f"Semantic search failed, using keyword results only: {exc}")
            semantic_results = []
        bm25_results = self.bm25_search(query, bm25_top_k)

        self._normalize(semantic_results)
        self._normalize(bm25_results)

        # The keyword scores of reference lists are already scaled down inside
        # the BM25 index; do the same for their semantic scores.
        penalty = self.config.reference_penalty
        if penalty != 1.0:
            for r in semantic_results:
                if r["chunk_id"] in self.reference_chunk_ids:
                    r["normalized_score"] *= penalty

        use_rrf = self.config.fusion_method == "rrf"
        semantic_weight = self.config.semantic_weight
        bm25_weight = self.config.bm25_weight
        rrf_k = self.config.rrf_k

        combined: dict[str, dict] = {}

        for rank, r in enumerate(semantic_results, start=1):
            combined[r["chunk_id"]] = {
                "chunk_id": r["chunk_id"],
                "payload": r["payload"],
                "semantic_score": r["normalized_score"],
                "bm25_score": 0.0,
                "semantic_rank": rank,
                "bm25_rank": None,
            }

        for rank, r in enumerate(bm25_results, start=1):
            entry = combined.get(r["chunk_id"])
            if entry is None:
                entry = combined[r["chunk_id"]] = {
                    "chunk_id": r["chunk_id"],
                    "payload": r["payload"],
                    "semantic_score": 0.0,
                    "bm25_score": 0.0,
                    "semantic_rank": None,
                    "bm25_rank": None,
                }
            entry["bm25_score"] = r["normalized_score"]
            entry["bm25_rank"] = rank

        for entry in combined.values():
            if use_rrf:
                score = 0.0
                if entry["semantic_rank"] is not None:
                    score += semantic_weight / (rrf_k + entry["semantic_rank"])
                if entry["bm25_rank"] is not None:
                    score += bm25_weight / (rrf_k + entry["bm25_rank"])
            else:
                score = (
                    semantic_weight * entry["semantic_score"]
                    + bm25_weight * entry["bm25_score"]
                )
            entry["combined_score"] = score

        return sorted(combined.values(), key=lambda x: x["combined_score"], reverse=True)

    def rerank(self, query: str, results: list[dict], top_k: int = 10) -> list[dict]:
        """
        Rerank results using Cohere API (optional but improves quality).

        Falls back to the hybrid order when no Cohere key is set or the API
        call fails.

        Args:
            query: Original query
            results: Results from hybrid_search
            top_k: Number of results to return after reranking

        Returns:
            Reranked list of results
        """
        if not self.config.cohere_api_key or not results:
            return results[:top_k]

        texts = [r["payload"]["text"] for r in results]

        try:
            response = self._http.post(
                "https://api.cohere.com/v2/rerank",
                headers={
                    "Authorization": f"Bearer {self.config.cohere_api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": self.config.rerank_model,
                    "query": query,
                    "documents": texts,
                    "top_n": min(top_k, len(texts)),
                },
                timeout=30,
            )
            if response.status_code != 200:
                raise RuntimeError(f"HTTP {response.status_code}: {response.text[:200]}")

            reranked = []
            for item in response.json()["results"]:
                result = dict(results[item["index"]])
                result["rerank_score"] = float(item["relevance_score"])
                reranked.append(result)
            if not reranked:
                raise RuntimeError("empty rerank response")
            return reranked
        except Exception as exc:
            print(f"Reranking failed, keeping hybrid order: {exc}")
            return results[:top_k]

    def _limit_per_paper(self, results: list[dict], top_k: int) -> list[dict]:
        """
        Pick the top_k results, taking at most max_chunks_per_paper from one
        paper. If that leaves fewer than top_k, the skipped chunks fill the
        remaining slots in their original order.
        """
        cap = self.config.max_chunks_per_paper
        if cap <= 0:
            return results[:top_k]

        selected, skipped = [], []
        per_paper: dict[str, int] = {}
        for r in results:
            if len(selected) >= top_k:
                break
            paper = r["payload"].get("paper_id") or r["payload"].get("title") or r["chunk_id"]
            if per_paper.get(paper, 0) < cap:
                per_paper[paper] = per_paper.get(paper, 0) + 1
                selected.append(r)
            else:
                skipped.append(r)

        if len(selected) < top_k:
            selected.extend(skipped[: top_k - len(selected)])
        return selected

    def retrieve(
        self,
        query: str,
        top_k: int = 8,
        use_hybrid: bool = True,
        use_reranker: Optional[bool] = None,
    ) -> list[RetrievalResult]:
        """
        Full retrieval pipeline - THIS IS WHAT api_server.py CALLS!

        Args:
            query: User's search query
            top_k: Number of results to return
            use_hybrid: False runs semantic search only
            use_reranker: Overrides the configured reranker setting for this call

        Returns:
            List of RetrievalResult objects ready for RAG generation
        """
        query = (query or "").strip()
        top_k = max(1, int(top_k or 8))
        if not query:
            return []

        pool = max(self.config.candidate_pool, top_k * 3)
        if use_hybrid:
            candidates = self.hybrid_search(query, semantic_top_k=pool, bm25_top_k=pool)
        else:
            candidates = self.semantic_search(query, pool)

        if use_reranker is None:
            use_reranker = self.config.use_reranker
        if use_reranker:
            ranked = self.rerank(query, candidates, top_k=min(max(top_k * 3, 20), len(candidates)))
        else:
            ranked = candidates

        final = self._limit_per_paper(ranked, top_k)

        return [
            RetrievalResult(
                chunk_id=r["payload"]["chunk_id"],
                paper_id=r["payload"].get("paper_id", ""),
                title=r["payload"].get("title", ""),
                authors=r["payload"].get("authors", ""),
                text=r["payload"].get("text", ""),
                score=float(r.get("rerank_score", r.get("combined_score", r.get("score", 0)))),
                chunk_type=r["payload"].get("chunk_type") or "",
                chunk_section=r["payload"].get("chunk_section") or "",
                pdf_url=_clean_link(r["payload"].get("pdf_url")),
                github_link=_clean_link(r["payload"].get("github_link")),
                video_link=_clean_link(r["payload"].get("video_link")),
                acm_url=_clean_link(r["payload"].get("acm_url")),
                abstract_url=_clean_link(r["payload"].get("abstract_url")),
            )
            for r in final
        ]


# For testing this file directly
if __name__ == "__main__":
    query = sys.argv[1] if len(sys.argv) > 1 else "3D Gaussian Splatting"

    print(f"Testing retrieval pipeline with query: '{query}'")
    print("=" * 60)

    pipeline = RetrievalPipeline()
    results = pipeline.retrieve(query, top_k=5)

    print(f"\nFound {len(results)} results:\n")

    for i, r in enumerate(results, 1):
        print(f"{i}. [{r.score:.4f}] {r.title[:60]}...")
        print(f"   Paper ID: {r.paper_id}")
        print(f"   Text preview: {r.text[:100]}...")
        print()
