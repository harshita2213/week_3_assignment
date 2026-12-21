#!/usr/bin/env python3
"""
RAG Generation Pipeline for SIGGRAPH 2025 Papers.

Uses the retrieval pipeline to find relevant chunks,
then generates an answer using an LLM via OpenRouter API.

Usage:
    from rag_generate import RAGGenerator, GenerationConfig, SYSTEM_PROMPT

    generator = RAGGenerator()
    result = generator.generate("What is 3D Gaussian Splatting?")
    print(result["answer"])
"""

import json
import os
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Iterator, Optional

import requests

from dotenv import load_dotenv
load_dotenv()

from retrieval_pipeline import RetrievalPipeline, RetrievalResult


# =============================================================================
# SYSTEM PROMPT - This tells the LLM how to behave
# =============================================================================
SYSTEM_PROMPT = """You are an expert research assistant specializing in computer graphics, specifically SIGGRAPH 2025 papers.

Your task is to answer questions using ONLY the provided research paper excerpts.

Rules:
1. Cite sources inline using [Paper Title] format, placed right after the claim they support. Copy the title exactly as it appears in the "Title:" line of the excerpt; never shorten, translate or number it.
2. Every factual statement needs at least one citation. When several papers support a point, cite each one in its own brackets.
3. Be comprehensive and technically accurate, and prefer specifics (methods, results, numbers) over generalities.
4. If the excerpts don't contain the answer, say so plainly and mention what the excerpts do cover.
5. Use LaTeX for math: $inline$ or $$block$$
6. Do NOT make up information not in the excerpts, and do NOT cite papers that are not in the excerpts.
7. Do NOT include a References section at the end
"""


# =============================================================================
# QUERY REFINEMENT PROMPT
# =============================================================================
QUERY_REFINEMENT_PROMPT = """You are an expert at refining search queries for academic paper retrieval.

Given a user's question, rewrite it as a clear, focused search query that will retrieve the most relevant research papers.

Keep it concise (under 20 words). Focus on key technical terms. Keep paper names, method names and acronyms from the question unchanged. Reply with the search query only.

User question: {query}

Refined search query:"""


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None or not value.strip():
        return default
    return value.strip().lower() not in ("false", "0", "no", "off")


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


def openrouter_model_id(model: str) -> str:
    """
    Return the id OpenRouter expects ("provider/model").
    A bare name such as "gpt-4o-mini" is treated as an OpenAI model.
    """
    model = (model or "").strip()
    return model if "/" in model else f"openai/{model}"


# =============================================================================
# CONFIGURATION
# =============================================================================
@dataclass
class GenerationConfig:
    """Configuration for the RAG generator. Defaults come from the environment."""
    # Model to use for answer generation
    llm_model: str = field(default_factory=lambda: os.getenv("LLM_MODEL") or "openai/gpt-4.1-mini")
    # Low temperature for factual answers
    temperature: float = field(default_factory=lambda: _env_float("TEMPERATURE", 0.1))
    # Max length of generated answer
    max_tokens: int = field(default_factory=lambda: _env_int("MAX_TOKENS", 1500))
    # Will load from env if not set
    openrouter_api_key: Optional[str] = None
    # Whether to refine queries before retrieval
    refine_query: bool = field(default_factory=lambda: _env_bool("REFINE_QUERY", True))
    # Cheaper model for refinement
    refinement_model: str = field(default_factory=lambda: os.getenv("REFINEMENT_MODEL") or "openai/gpt-4.1-nano")
    # Number of chunks to retrieve
    retrieval_top_k: int = field(default_factory=lambda: _env_int("RETRIEVAL_TOP_K", 8))
    # Whether retrieved chunks are reranked (needs a Cohere key)
    use_reranker: bool = field(default_factory=lambda: _env_bool("USE_RERANKER", True))
    # All models are reached through OpenRouter; kept for api_server.py
    llm_provider: str = field(default_factory=lambda: os.getenv("LLM_PROVIDER") or "openrouter")
    # Longest excerpt (characters) passed to the LLM from a single chunk
    max_chunk_chars: int = field(default_factory=lambda: _env_int("MAX_CHUNK_CHARS", 3000))


# =============================================================================
# RAG GENERATOR CLASS
# =============================================================================
class RAGGenerator:
    """
    Main RAG class - this is what api_server.py uses!

    Flow:
    1. Refine the user's query (optional)
    2. Retrieve relevant chunks using the retrieval pipeline
    3. Format chunks into context
    4. Generate answer using LLM
    5. Return answer with source metadata
    """

    def __init__(self, config: Optional[GenerationConfig] = None, retrieval_pipeline=None):
        """
        Initialize the RAG generator.

        Args:
            config: Optional configuration object
            retrieval_pipeline: Optional pre-initialized retrieval pipeline
        """
        self.config = config or GenerationConfig()

        self.openrouter_api_key = self.config.openrouter_api_key or os.getenv("OPENROUTER_API_KEY")
        if not self.openrouter_api_key:
            raise ValueError("OPENROUTER_API_KEY not set")

        self.openrouter_base_url = (os.getenv("OPENROUTER_BASE_URL") or "https://openrouter.ai/api/v1").rstrip("/")
        self._session = requests.Session()
        self._refined_cache: "OrderedDict[str, str]" = OrderedDict()

        self.retrieval = retrieval_pipeline or RetrievalPipeline()

    # ------------------------------------------------------------------
    # OpenRouter helpers
    # ------------------------------------------------------------------
    def _headers(self) -> dict:
        return {
            "Authorization": f"Bearer {self.openrouter_api_key}",
            "Content-Type": "application/json",
        }

    @staticmethod
    def _error_message(response: requests.Response) -> str:
        """Readable message for a failed OpenRouter response."""
        try:
            error = response.json().get("error")
        except ValueError:
            error = None
        if isinstance(error, dict) and error.get("message"):
            detail = error["message"]
        elif error:
            detail = str(error)
        else:
            detail = response.text[:200]
        return f"LLM request failed (HTTP {response.status_code}): {detail}"

    def _post_chat(self, payload: dict, stream: bool = False, timeout: float = 90.0, retries: int = 2) -> requests.Response:
        """
        POST to the chat completions endpoint.
        Rate limits and server errors are retried; any other failure raises.
        """
        last_error = "no attempt made"
        for attempt in range(retries + 1):
            try:
                response = self._session.post(
                    f"{self.openrouter_base_url}/chat/completions",
                    headers=self._headers(),
                    json=payload,
                    stream=stream,
                    timeout=timeout,
                )
            except requests.RequestException as exc:
                last_error = f"LLM request failed: {exc}"
            else:
                if response.status_code == 200:
                    return response
                last_error = self._error_message(response)
                response.close()
                if response.status_code != 429 and response.status_code < 500:
                    break
            if attempt < retries:
                time.sleep(1.0 * (2 ** attempt))
        raise RuntimeError(last_error)

    # ------------------------------------------------------------------
    # Query refinement
    # ------------------------------------------------------------------
    def refine_query(self, query: str) -> str:
        """
        Use LLM to improve the search query (optional but helps retrieval).

        Args:
            query: Original user query

        Returns:
            Refined query (or original if refinement disabled/fails)
        """
        if not self.config.refine_query or not (query or "").strip():
            return query

        cached = self._refined_cache.get(query)
        if cached is not None:
            self._refined_cache.move_to_end(query)
            return cached

        payload = {
            "model": openrouter_model_id(self.config.refinement_model),
            "messages": [{"role": "user", "content": QUERY_REFINEMENT_PROMPT.format(query=query)}],
            "temperature": 0.3,
            "max_tokens": 100,
        }

        try:
            response = self._post_chat(payload, timeout=20.0, retries=0)
            refined = response.json()["choices"][0]["message"]["content"] or ""
        except Exception as exc:
            print(f"Query refinement failed, using the original query: {exc}")
            return query

        refined = refined.strip().splitlines()[0].strip() if refined.strip() else ""
        if refined.lower().startswith("refined search query:"):
            refined = refined[len("refined search query:"):].strip()
        refined = refined.strip("\"'`“”‘’ ")

        # An empty or runaway reply is worse than the user's own words.
        if not refined or len(refined) > 300:
            return query

        self._refined_cache[query] = refined
        if len(self._refined_cache) > 256:
            self._refined_cache.popitem(last=False)
        return refined

    # ------------------------------------------------------------------
    # Prompt building
    # ------------------------------------------------------------------
    def _format_context(self, results: list[RetrievalResult]) -> str:
        """
        Format retrieved chunks into a context string for the LLM.

        Args:
            results: List of RetrievalResult objects

        Returns:
            Formatted context string
        """
        limit = self.config.max_chunk_chars
        formatted = []
        for i, result in enumerate(results, start=1):
            text = (result.text or "").strip()
            if limit > 0 and len(text) > limit:
                text = text[:limit].rsplit(" ", 1)[0] + " ..."
            formatted.append(
                f"--- Source {i} ---\n"
                f"Title: {result.title}\n"
                f"Authors: {result.authors}\n"
                f"Section: {result.chunk_section}\n"
                f"\n"
                f"Content:\n"
                f"{text}\n"
            )
        return "\n".join(formatted)

    def _build_sources_metadata(self, results: list[RetrievalResult]) -> list[dict]:
        """
        Build list of unique source papers for citations.
        The frontend displays these as clickable source links.

        Args:
            results: List of RetrievalResult objects

        Returns:
            List of unique source metadata dicts
        """
        seen = {}
        for result in results:
            if result.title not in seen:
                seen[result.title] = {
                    "title": result.title,
                    "authors": result.authors,
                    "pdf_url": result.pdf_url,
                    "github_link": result.github_link,
                    "video_link": result.video_link,
                    "acm_url": result.acm_url,
                    "abstract_url": result.abstract_url,
                }
        return list(seen.values())

    def _build_user_message(self, query: str, context: str, num_excerpts: Optional[int] = None) -> str:
        """The user turn sent to the LLM: the question plus the excerpts."""
        provided = f"{num_excerpts} research paper excerpts" if num_excerpts else "research paper excerpts"
        return (
            "Based on the following research paper excerpts, answer this question.\n"
            "\n"
            f"Question: {query}\n"
            "\n"
            "Research Paper Excerpts:\n"
            f"{context}\n"
            "\n"
            f"You have been given {provided}. Review all of them and cite every paper that is relevant to the question.\n"
            "Remember to cite papers inline using [Paper Title] format with the exact title, "
            "and do not add a References section."
        )

    def _chat_payload(self, query: str, context: str, num_excerpts: Optional[int], stream: bool) -> dict:
        payload = {
            "model": openrouter_model_id(self.config.llm_model),
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": self._build_user_message(query, context, num_excerpts)},
            ],
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
        }
        if stream:
            payload["stream"] = True
        return payload

    # ------------------------------------------------------------------
    # Answer generation
    # ------------------------------------------------------------------
    def _call_llm(self, query: str, context: str, num_excerpts: Optional[int] = None) -> str:
        """
        Call OpenRouter API to generate an answer.

        Args:
            query: User's question
            context: Formatted context from retrieved chunks
            num_excerpts: Number of excerpts in the context (optional)

        Returns:
            Generated answer string
        """
        response = self._post_chat(self._chat_payload(query, context, num_excerpts, stream=False))
        data = response.json()
        if isinstance(data, dict) and data.get("error"):
            error = data["error"]
            raise RuntimeError(f"LLM request failed: {error.get('message') if isinstance(error, dict) else error}")
        answer = data["choices"][0]["message"]["content"]
        if not answer:
            raise RuntimeError("The LLM returned an empty answer")
        return answer

    def stream_answer(self, query: str, results: list[RetrievalResult]) -> Iterator[str]:
        """
        Generate an answer and yield it piece by piece as the LLM writes it.
        Used by api_server.py for the streaming endpoints.

        Args:
            query: User's question
            results: Retrieved chunks to answer from

        Yields:
            Text fragments of the answer, in order
        """
        context = self._format_context(results)
        response = self._post_chat(self._chat_payload(query, context, len(results), stream=True), stream=True)

        try:
            # OpenRouter sends UTF-8 without declaring a charset.
            response.encoding = "utf-8"
            for line in response.iter_lines(decode_unicode=True):
                if not line or not line.startswith("data:"):
                    continue  # blank separators and ": keep-alive" comments
                data = line[len("data:"):].strip()
                if data == "[DONE]":
                    break
                try:
                    chunk = json.loads(data)
                except json.JSONDecodeError:
                    continue
                if chunk.get("error"):
                    error = chunk["error"]
                    raise RuntimeError(
                        f"LLM stream failed: {error.get('message') if isinstance(error, dict) else error}"
                    )
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                content = (choices[0].get("delta") or {}).get("content")
                if content:
                    yield content
        finally:
            response.close()

    def generate(self, query: str, top_k: Optional[int] = None, return_sources: bool = True) -> dict:
        """
        Full RAG pipeline - retrieve relevant chunks and generate an answer.
        THIS IS THE MAIN METHOD THAT api_server.py CALLS!

        Args:
            query: User's question
            top_k: Number of chunks to retrieve (uses config default if None)
            return_sources: Whether to include source metadata

        Returns:
            Dict with query, refined_query, answer, and sources
        """
        refined = self.refine_query(query)

        results = self.retrieval.retrieve(
            refined,
            top_k=top_k or self.config.retrieval_top_k,
            use_reranker=self.config.use_reranker,
        )

        if not results:
            return {
                "query": query,
                "refined_query": refined,
                "answer": "I couldn't find any relevant papers to answer this question.",
                "sources": [],
            }

        context = self._format_context(results)
        answer = self._call_llm(query, context, len(results))

        return {
            "query": query,
            "refined_query": refined,
            "answer": answer,
            "sources": self._build_sources_metadata(results) if return_sources else [],
        }


# =============================================================================
# CLI FOR TESTING
# =============================================================================
if __name__ == "__main__":
    import sys

    query = sys.argv[1] if len(sys.argv) > 1 else "What is 3D Gaussian Splatting?"

    print("Initializing RAG Generator...")
    generator = RAGGenerator()

    print(f"\nQuery: {query}")
    print("=" * 60)

    result = generator.generate(query)

    print(f"Refined Query: {result.get('refined_query', 'N/A')}")
    print("=" * 60)
    print("\nAnswer:")
    print(result['answer'])
    print("=" * 60)
    print(f"\nSources: {len(result.get('sources', []))} papers")
    for source in result.get('sources', []):
        print(f"  - {source['title']}")
