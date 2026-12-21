#!/usr/bin/env python3
"""
FastAPI Server for SIGGRAPH 2025 RAG Pipeline.

Provides REST API for the RAG pipeline.
The frontend (Next.js, in /frontend) calls this API.

Requirements:
    pip install -r requirements.txt

Usage:
    python api_server.py
"""

import json
import os
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncGenerator, Optional

from fastapi import FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from starlette.concurrency import iterate_in_threadpool, run_in_threadpool

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from rag_generate import RAGGenerator, GenerationConfig, SYSTEM_PROMPT


# Global instances
rag_generator: Optional[RAGGenerator] = None
init_error: Optional[str] = None

# Paths
BASE_DIR = Path(__file__).parent

# Limits that protect the paid APIs behind a public URL
MAX_QUERY_CHARS = 500
MAX_TOP_K = 20
RATE_LIMIT_PER_MINUTE = int(os.getenv("RATE_LIMIT_PER_MINUTE") or 20)  # per client IP, 0 = off

_recent_requests: dict[str, deque] = defaultdict(deque)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize RAG pipeline on startup."""
    global rag_generator, init_error

    print("\n" + "="*60)
    print("🚀 Initializing RAG pipeline...")
    print("="*60)

    try:
        # Model, temperature, top-k, refinement and reranker come from the environment.
        config = GenerationConfig()
        rag_generator = await run_in_threadpool(RAGGenerator, config)
        print("\n✅ RAG pipeline ready!")
    except Exception as e:
        # Keep the server up so /health can report what is missing.
        init_error = str(e)
        print(f"\n❌ RAG pipeline failed to start: {init_error}")
    print("="*60 + "\n")

    yield

    print("\n👋 Shutting down...")


app = FastAPI(
    title="SIGGRAPH 2025 RAG API",
    description="RAG pipeline for SIGGRAPH 2025 papers",
    version="1.0.0",
    lifespan=lifespan
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Request/Response models
class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=MAX_QUERY_CHARS)
    top_k: Optional[int] = Field(8, ge=1, le=MAX_TOP_K)
    refine_query: Optional[bool] = True
    use_reranker: Optional[bool] = True
    temperature: Optional[float] = 0.3


class QueryResponse(BaseModel):
    query: str
    refined_query: Optional[str] = None
    answer: str
    sources: list[dict] = []
    processing_time: float


# Helpers
def require_generator() -> RAGGenerator:
    """Return the RAG pipeline, or answer 503 while it is unavailable."""
    if not rag_generator:
        detail = "RAG pipeline not initialized"
        if init_error:
            detail += f": {init_error}"
        raise HTTPException(status_code=503, detail=detail)
    return rag_generator


def client_ip(headers, client) -> str:
    """Caller's address; behind a hosting proxy it is in X-Forwarded-For."""
    forwarded = headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return client.host if client else "unknown"


def rate_limit_exceeded(ip: str) -> bool:
    """Record a request from ip; True when it is over the per-minute limit."""
    if RATE_LIMIT_PER_MINUTE <= 0:
        return False

    now = time.monotonic()
    if len(_recent_requests) > 5000:
        for key in [k for k, v in _recent_requests.items() if not v or now - v[-1] > 60]:
            del _recent_requests[key]

    window = _recent_requests[ip]
    while window and now - window[0] > 60:
        window.popleft()
    if len(window) >= RATE_LIMIT_PER_MINUTE:
        return True
    window.append(now)
    return False


def enforce_rate_limit(request: Request) -> None:
    if rate_limit_exceeded(client_ip(request.headers, request.client)):
        raise HTTPException(
            status_code=429,
            detail="Too many requests. Please wait a minute and try again."
        )


def api_description() -> dict:
    return {
        "service": "SIGGRAPH 2025 RAG API",
        "version": "1.0.0",
        "endpoints": {
            "GET /health": "Health check",
            "GET /api/info": "API information",
            "GET /api/stream": "Query with streaming progress and answer (SSE)",
            "POST /api/query": "Query endpoint (non-streaming)",
            "WS /ws/query": "Query over WebSocket",
            "GET /docs": "API documentation"
        }
    }


# API Endpoints
@app.get("/")
async def root():
    """API information (the UI is the separate Next.js frontend)."""
    return api_description()


@app.get("/health")
async def health():
    """Health check."""
    response = {
        "status": "healthy",
        "rag_initialized": rag_generator is not None,
        "timestamp": time.time()
    }
    if init_error:
        response["error"] = init_error
    return response


@app.get("/api/info")
async def api_info():
    """API information."""
    info = api_description()
    if rag_generator:
        info["pipeline"] = {
            "chunks": len(rag_generator.retrieval.chunks),
            "embedding_model": rag_generator.retrieval.embedder.model,
            "llm_model": rag_generator.config.llm_model,
            "search": "hybrid (semantic + BM25)",
            "fusion": rag_generator.retrieval.config.fusion_method,
            "reranker": "cohere"
            if rag_generator.retrieval.config.use_reranker and rag_generator.retrieval.config.cohere_api_key
            else "none",
        }
    return info


@app.post("/api/query", response_model=QueryResponse)
async def query_endpoint(request: QueryRequest, http_request: Request):
    """
    Query the RAG pipeline.
    Returns answer with citations and sources.
    """
    generator = require_generator()
    enforce_rate_limit(http_request)

    start_time = time.time()

    try:
        # Run in thread pool to avoid blocking
        response = await run_in_threadpool(
            generator.generate,
            request.query,
            top_k=request.top_k,
            return_sources=True
        )

        processing_time = time.time() - start_time

        return QueryResponse(
            query=response["query"],
            refined_query=response.get("refined_query"),
            answer=response["answer"],
            sources=response.get("sources", []),
            processing_time=processing_time
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


async def rag_events(
    query: str,
    top_k: int = 8,
    refine_query: bool = True,
    use_reranker: bool = True
) -> AsyncGenerator[dict, None]:
    """
    Run the RAG pipeline and yield one event per step:
    progress updates, answer chunks as the LLM writes them, then the
    complete answer with its sources. Shared by the SSE and WebSocket endpoints.
    """
    generator = rag_generator
    start_time = time.time()
    query = query.strip()

    try:
        # Stage 1: Refining query
        refined = query
        if refine_query and generator.config.refine_query:
            yield {"type": "progress", "message": "Refining query...", "stage": "refining"}

            refined = await run_in_threadpool(generator.refine_query, query)

            if refined != query:
                yield {
                    "type": "progress",
                    "message": f"Refined: {refined}",
                    "stage": "refined",
                    "original": query,
                    "refined": refined
                }

        # Stage 2: Searching
        total_chunks = len(generator.retrieval.chunks)
        yield {
            "type": "progress",
            "message": f"Searching {total_chunks:,} paper chunks (semantic + keyword)...",
            "stage": "semantic_search"
        }

        results = await run_in_threadpool(
            generator.retrieval.retrieve,
            refined,
            top_k=top_k,
            use_reranker=use_reranker and generator.retrieval.config.use_reranker
        )

        if not results:
            yield {"type": "error", "message": "No relevant papers found"}
            return

        num_papers = len(set(r.paper_id for r in results))
        yield {
            "type": "progress",
            "message": f"Found {len(results)} sources from {num_papers} papers",
            "stage": "found",
            "num_chunks": len(results),
            "num_papers": num_papers
        }

        # Stage 3: Generating
        yield {"type": "progress", "message": "Generating answer...", "stage": "generating"}

        sources = generator._build_sources_metadata(results)

        # The LLM stream is read in a worker thread so other requests keep moving.
        answer_chunks = []
        llm_stream = generator.stream_answer(query, results)
        try:
            async for content in iterate_in_threadpool(llm_stream):
                answer_chunks.append(content)
                yield {"type": "chunk", "content": content}
        finally:
            try:
                llm_stream.close()
            except ValueError:
                pass  # still being read by the worker thread

        answer = "".join(answer_chunks)
        if not answer.strip():
            yield {"type": "error", "message": "The model returned an empty answer. Please try again."}
            return

        # Stage 4: Complete
        yield {
            "type": "complete",
            "answer": answer,
            "sources": sources,
            "refined_query": refined if refined != query else None,
            "processing_time": time.time() - start_time
        }

    except Exception as e:
        yield {"type": "error", "message": str(e)}


async def stream_rag_response(
    query: str,
    top_k: int = 8,
    refine_query: bool = True,
    use_reranker: bool = True
) -> AsyncGenerator[str, None]:
    """
    Stream RAG response with real-time progress updates.
    Uses Server-Sent Events (SSE) format.
    """
    async for event in rag_events(query, top_k, refine_query, use_reranker):
        yield f"data: {json.dumps(event)}\n\n"


@app.get("/api/stream")
async def stream_query(
    request: Request,
    query: str = Query(..., description="Your question", min_length=1, max_length=MAX_QUERY_CHARS),
    top_k: int = Query(8, description="Number of sources", ge=1, le=MAX_TOP_K),
    refine_query: bool = Query(True, description="Refine query"),
    use_reranker: bool = Query(True, description="Use reranker")
):
    """
    Stream query results with real-time progress updates.
    Returns Server-Sent Events (SSE).
    """
    require_generator()
    enforce_rate_limit(request)

    if not query.strip():
        raise HTTPException(status_code=422, detail="Query is required")

    return StreamingResponse(
        stream_rag_response(query, top_k, refine_query, use_reranker),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no"
        }
    )


@app.websocket("/ws/query")
async def websocket_query(websocket: WebSocket):
    """
    WebSocket endpoint for real-time RAG streaming with detailed progress updates.
    """
    await websocket.accept()

    try:
        # Receive query parameters
        data = await websocket.receive_json()
        query = str(data.get("query", "")).strip()[:MAX_QUERY_CHARS]
        try:
            top_k = min(max(int(data.get("top_k", 8)), 1), MAX_TOP_K)
        except (TypeError, ValueError):
            top_k = 8
        refine_query_flag = bool(data.get("refine_query", True))
        use_reranker = bool(data.get("use_reranker", True))

        if not query:
            await websocket.send_json({"type": "error", "message": "Query is required"})
            return

        if not rag_generator:
            await websocket.send_json({"type": "error", "message": "RAG pipeline not initialized"})
            return

        if rate_limit_exceeded(client_ip(websocket.headers, websocket.client)):
            await websocket.send_json({
                "type": "error",
                "message": "Too many requests. Please wait a minute and try again."
            })
            return

        async for event in rag_events(query, top_k, refine_query_flag, use_reranker):
            await websocket.send_json(event)

    except WebSocketDisconnect:
        print("WebSocket disconnected")
    except Exception as e:
        try:
            await websocket.send_json({"type": "error", "message": str(e)})
        except Exception:
            pass
    finally:
        try:
            await websocket.close()
        except Exception:
            pass


if __name__ == "__main__":
    import uvicorn

    # Get port from environment variable (for deployment) or use 8082 for local dev
    port = int(os.getenv("PORT", 8082))

    print(f"""
╔════════════════════════════════════════════════════════════════╗
║           SIGGRAPH 2025 RAG API Server                        ║
╠════════════════════════════════════════════════════════════════╣
║                                                                ║
║  Starting server on http://0.0.0.0:{port}                     ║
║                                                                ║
║  Endpoints:                                                    ║
║    • GET  /health        - Health check                        ║
║    • GET  /docs          - API Documentation                   ║
║    • GET  /api/stream    - Streaming query (SSE)               ║
║    • POST /api/query     - Query endpoint                      ║
║    • WS   /ws/query      - WebSocket streaming                 ║
║                                                                ║
╚════════════════════════════════════════════════════════════════╝
""")

    # RELOAD=true restarts the server when a source file changes (local development).
    uvicorn.run(
        "api_server:app",
        host="0.0.0.0",
        port=port,
        reload=os.getenv("RELOAD", "").strip().lower() in ("1", "true", "yes"),
        log_level="info"
    )
