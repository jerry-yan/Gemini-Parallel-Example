"""
Standalone chunk retrieval against Azure PostgreSQL with pgvector + FTS.

Supports three search modes:
  - fts:    Full-text search (exact terms, numbers, names)
  - vector: Semantic search  (concepts, themes, similarity)
  - hybrid: FTS candidates reranked by vector similarity (recommended)
"""
from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass
from typing import Optional

import psycopg2
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

logger = logging.getLogger(__name__)

# ── Config ───────────────────────────────────────────────────────────────────

EMBEDDING_MODEL = "text-embedding-3-small"
DEFAULT_TOP_K = 10
MAX_TOP_K = 20
MIN_FTS_FOR_HYBRID = 10
DEFAULT_FTS_CANDIDATES = 50

_openai_client: OpenAI | None = None


# ── Data classes ─────────────────────────────────────────────────────────────

@dataclass
class ChunkResult:
    """Single chunk returned from a search."""
    id: int
    chunk_index: int
    kind: str
    chunk_text: Optional[str]
    chunk_summary: Optional[str]
    page_number: list[int]
    section_title: Optional[str]
    document_id: int
    doc_title: Optional[str]
    doc_file_name: str
    doc_broker: Optional[str]
    doc_publication_date: Optional[str]
    doc_parsed_ticker: list[str]
    fts_rank: Optional[float] = None
    vector_distance: Optional[float] = None


# ── Connection ───────────────────────────────────────────────────────────────

def get_connection() -> psycopg2.extensions.connection:
    return psycopg2.connect(
        host=os.environ["AZURE_POSTGRES_HOST"],
        database=os.environ["AZURE_POSTGRES_DB"],
        user=os.environ["AZURE_POSTGRES_USER"],
        password=os.environ["AZURE_POSTGRES_PASSWORD"],
        port=os.environ["AZURE_POSTGRES_PORT"],
        sslmode="require",
    )


# ── Embedding ────────────────────────────────────────────────────────────────

def _get_openai_client() -> OpenAI:
    global _openai_client
    if _openai_client is None:
        _openai_client = OpenAI()
    return _openai_client


def embed_query(text: str) -> Optional[list[float]]:
    """Return the embedding vector for *text*, or None on failure."""
    try:
        resp = _get_openai_client().embeddings.create(
            input=text,
            model=EMBEDDING_MODEL,
        )
        return resp.data[0].embedding
    except Exception as e:
        logger.error("Embedding failed: %s", e)
        return None


# ── Row → ChunkResult mapper ────────────────────────────────────────────────

_CHUNK_COLS = (
    "c.id, c.chunk_index, c.kind, c.chunk_text, c.chunk_summary, "
    "c.page_number, c.section_title, c.document_id, "
    "d.title, d.file_name, d.broker, d.publication_date, d.parsed_ticker"
)


def _row_to_chunk(row: tuple, *, fts_rank=None, vector_distance=None) -> ChunkResult:
    return ChunkResult(
        id=row[0],
        chunk_index=row[1],
        kind=row[2],
        chunk_text=row[3],
        chunk_summary=row[4],
        page_number=row[5] or [],
        section_title=row[6],
        document_id=row[7],
        doc_title=row[8],
        doc_file_name=row[9],
        doc_broker=row[10],
        doc_publication_date=str(row[11]) if row[11] else None,
        doc_parsed_ticker=row[12] or [],
        fts_rank=fts_rank,
        vector_distance=vector_distance,
    )


# ── Search implementations ───────────────────────────────────────────────────

def _search_fts(cur, query: str, top_k: int) -> list[ChunkResult]:
    sql = f"""
        SELECT {_CHUNK_COLS},
               ts_rank(c.search_tsv, websearch_to_tsquery('english', %s)) AS rank
          FROM rag_chunk c
          JOIN rag_document d ON d.id = c.document_id
         WHERE c.is_placeholder = false
           AND c.search_tsv IS NOT NULL
           AND c.search_tsv @@ websearch_to_tsquery('english', %s)
         ORDER BY rank DESC
         LIMIT %s
    """
    cur.execute(sql, [query, query, top_k])
    return [_row_to_chunk(r[:-1], fts_rank=r[-1]) for r in cur.fetchall()]


def _search_vector(
    cur,
    query: str,
    top_k: int,
    query_embedding: Optional[list[float]] = None,
) -> list[ChunkResult]:
    if query_embedding is None:
        query_embedding = embed_query(query)
    if query_embedding is None:
        return []

    emb_literal = _embedding_literal(query_embedding)
    sql = f"""
        SELECT {_CHUNK_COLS},
               c.dense_text_embedding <=> %s::vector AS distance
          FROM rag_chunk c
          JOIN rag_document d ON d.id = c.document_id
         WHERE c.is_placeholder = false
           AND c.dense_text_embedding IS NOT NULL
         ORDER BY distance ASC
         LIMIT %s
    """
    cur.execute(sql, [emb_literal, top_k])
    return [_row_to_chunk(r[:-1], vector_distance=r[-1]) for r in cur.fetchall()]


def _search_hybrid(cur, query: str, top_k: int) -> list[ChunkResult]:
    # Step 1 — FTS candidates
    fts_chunks = _search_fts(cur, query, DEFAULT_FTS_CANDIDATES)
    if len(fts_chunks) < MIN_FTS_FOR_HYBRID:
        logger.info("Hybrid fallback: only %d FTS hits, using pure vector", len(fts_chunks))
        return _search_vector(cur, query, top_k)

    # Step 2 — embed query once
    query_embedding = embed_query(query)
    if query_embedding is None:
        return fts_chunks[:top_k]

    # Step 3 — rerank FTS candidates by cosine distance
    candidate_ids = [c.id for c in fts_chunks]
    emb_literal = _embedding_literal(query_embedding)
    placeholders = ",".join(["%s"] * len(candidate_ids))
    sql = f"""
        SELECT {_CHUNK_COLS},
               c.dense_text_embedding <=> %s::vector AS distance
          FROM rag_chunk c
          JOIN rag_document d ON d.id = c.document_id
         WHERE c.id IN ({placeholders})
           AND c.dense_text_embedding IS NOT NULL
         ORDER BY distance ASC
         LIMIT %s
    """
    cur.execute(sql, [emb_literal, *candidate_ids, top_k])
    reranked = [_row_to_chunk(r[:-1], vector_distance=r[-1]) for r in cur.fetchall()]

    # Back-fill from FTS if some candidates lacked embeddings
    if len(reranked) < top_k:
        seen = {c.id for c in reranked}
        for fc in fts_chunks:
            if fc.id not in seen:
                reranked.append(fc)
                if len(reranked) >= top_k:
                    break

    return reranked


# ── Helpers ──────────────────────────────────────────────────────────────────

def _embedding_literal(vec: list[float]) -> str:
    """Format a Python list as a pgvector literal string '[0.1,0.2,...]'."""
    return "[" + ",".join(f"{v:.8f}" for v in vec) + "]"


# ── Formatting ───────────────────────────────────────────────────────────────

def format_results(chunks: list[ChunkResult], mode: str, elapsed: float) -> str:
    if not chunks:
        return "No documents found. Try different search terms or broaden your search."

    lines = [f"Found {len(chunks)} chunks (mode: {mode}, {elapsed:.2f}s)\n"]
    for i, c in enumerate(chunks, 1):
        if c.vector_distance is not None:
            score_str = f"Similarity: {1 - c.vector_distance:.1%}"
        elif c.fts_rank is not None:
            score_str = f"FTS Rank: {c.fts_rank:.3f}"
        else:
            score_str = ""

        lines.append(f"--- Chunk {i} ({score_str}) ---")
        lines.append(f"Document: {c.doc_title or c.doc_file_name}")
        if c.doc_broker:
            lines.append(f"Broker: {c.doc_broker}")
        if c.doc_publication_date:
            lines.append(f"Date: {c.doc_publication_date}")
        if c.doc_parsed_ticker:
            lines.append(f"Tickers: {', '.join(c.doc_parsed_ticker[:5])}")
        lines.append(f"Type: {c.kind}")
        if c.page_number:
            lines.append(f"Pages: {', '.join(str(p) for p in c.page_number[:3])}")

        text = c.chunk_text or c.chunk_summary or f"[No text — {c.kind} chunk]"
        if len(text) > 1000:
            text = text[:1000] + "... [truncated]"
        lines.append(f"Content: {text}\n")

    return "\n".join(lines)


# ── Public API ───────────────────────────────────────────────────────────────

def retrieve_chunks(
    query: str,
    mode: str = "hybrid",
    top_k: int = DEFAULT_TOP_K,
) -> tuple[str, list[ChunkResult]]:
    """
    Search financial documents via FTS, vector, or hybrid.

    Returns (formatted_text, list_of_ChunkResult).
    """
    start = time.time()
    top_k = max(1, min(top_k, MAX_TOP_K))
    mode = mode.lower().strip()
    if mode not in ("fts", "vector", "hybrid"):
        mode = "hybrid"

    conn = get_connection()
    try:
        cur = conn.cursor()

        if mode == "fts":
            chunks = _search_fts(cur, query, top_k)
            if len(chunks) < MIN_FTS_FOR_HYBRID:
                vec = _search_vector(cur, query, top_k)
                if len(vec) > len(chunks):
                    chunks, mode = vec, "vector (fallback)"

        elif mode == "vector":
            chunks = _search_vector(cur, query, top_k)
            if not chunks:
                fts = _search_fts(cur, query, top_k)
                if fts:
                    chunks, mode = fts, "fts (fallback)"

        else:  # hybrid
            chunks = _search_hybrid(cur, query, top_k)

        cur.close()
    finally:
        conn.close()

    elapsed = time.time() - start
    logger.info("retrieve_chunks mode=%s query='%s' → %d chunks in %.2fs",
                mode, query[:50], len(chunks), elapsed)

    return format_results(chunks, mode, elapsed), chunks


# ── Quick CLI test ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    q = " ".join(sys.argv[1:]) or " MSFT revenue growth"
    text, _ = retrieve_chunks(q, mode="hybrid", top_k=5)
    print(text)