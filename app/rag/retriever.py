"""RAG chunking, embedding, pgvector indexing, and search_docs retrieval."""

import hashlib
import logging
import math
from pathlib import Path

import numpy as np
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from sqlalchemy import text
from sqlalchemy.orm import Session

logger = logging.getLogger(__name__)

from app.config import settings
from app.models import DocumentChunk

KB_DIR = Path("docs/knowledge_base")


def embed_text(text_value: str) -> list[float]:
    """Embed text using Gemini embeddings when live, or deterministic hash vector."""
    if not settings.mock_llm and settings.llm_api_key:
        try:
            embedder = GoogleGenerativeAIEmbeddings(
                model="models/text-embedding-004",
                google_api_key=settings.llm_api_key,
            )
            return [float(x) for x in embedder.embed_query(text_value)]
        except Exception as exc:  # noqa: BLE001
            logger.warning("Gemini embedding failed, using hash fallback: %s", exc)

    # Lightweight 128-dim bag-of-words hash embedding (for offline/CI & fallback)
    vec = np.zeros(128, dtype=float)
    words = text_value.lower().replace("_", " ").split()
    for w in words:
        clean = "".join(ch for ch in w if ch.isalnum())
        if not clean:
            continue
        idx = int(hashlib.md5(clean.encode("utf-8")).hexdigest(), 16) % 128
        vec[idx] += 1.0
    norm = math.sqrt(float(np.sum(vec * vec)))
    return (vec / norm).tolist() if norm > 0 else vec.tolist()


def index_knowledge_base(db: Session, kb_dir: Path = KB_DIR) -> int:
    """Read markdown docs, embed chunks, and store in Postgres/pgvector."""
    db.query(DocumentChunk).delete()
    count = 0
    for md_path in sorted(kb_dir.glob("*.md")):
        raw = md_path.read_text(encoding="utf-8").strip()
        chunks = [c.strip() for c in raw.split("\n\n") if c.strip()]
        if not chunks:
            chunks = [raw]
        for idx, chunk in enumerate(chunks):
            db.add(
                DocumentChunk(
                    source_file=md_path.name,
                    chunk_index=idx,
                    content=chunk[:2000],
                    embedding=embed_text(chunk),
                )
            )
            count += 1
    db.commit()

    # Sync pgvector column on PostgreSQL
    if db.bind and db.bind.dialect.name == "postgresql":
        db.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        db.execute(
            text(
                "ALTER TABLE document_chunks "
                "ADD COLUMN IF NOT EXISTS embedding_vec vector"
            )
        )
        rows = db.query(DocumentChunk).all()
        for r in rows:
            vec_literal = "[" + ",".join(f"{x:.6f}" for x in r.embedding) + "]"
            db.execute(
                text(
                    "UPDATE document_chunks SET embedding_vec = CAST(:v AS vector) "
                    "WHERE id = :id"
                ),
                {"v": vec_literal, "id": r.id},
            )
        db.commit()
    return count


def search_docs(db: Session, query: str, top_k: int = 3) -> list[dict]:
    """Retrieve top_k relevant policy chunks with source_file citations."""
    q_vec = embed_text(query)

    if db.bind and db.bind.dialect.name == "postgresql":
        try:
            vec_literal = "[" + ",".join(f"{x:.6f}" for x in q_vec) + "]"
            sql = text(
                "SELECT source_file, content, "
                "1 - (embedding_vec <=> CAST(:q AS vector)) AS score "
                "FROM document_chunks WHERE embedding_vec IS NOT NULL "
                "ORDER BY embedding_vec <=> CAST(:q AS vector) LIMIT :k"
            )
            res = db.execute(sql, {"q": vec_literal, "k": top_k}).fetchall()
            if res:
                return [
                    {
                        "source_file": r[0],
                        "content": r[1],
                        "score": round(float(r[2]), 4),
                    }
                    for r in res
                ]
        except Exception as exc:  # noqa: BLE001
            logger.warning("pgvector search failed, using NumPy fallback: %s", exc)

    rows = db.query(DocumentChunk).all()
    if not rows:
        return []
    q_np = np.array(q_vec, dtype=float)
    q_norm = np.linalg.norm(q_np) + 1e-9

    scored = []
    for r in rows:
        d_np = np.array(r.embedding, dtype=float)
        if len(d_np) != len(q_np):
            continue
        score = float(np.dot(q_np, d_np) / (q_norm * (np.linalg.norm(d_np) + 1e-9)))
        scored.append(
            {
                "source_file": r.source_file,
                "content": r.content,
                "score": round(score, 4),
            }
        )
    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:top_k]