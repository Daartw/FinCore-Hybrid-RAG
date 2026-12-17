"""Ingesta y recuperación de documentos de políticas (RAG sobre pgvector)."""

from __future__ import annotations

import bisect
import logging
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import get_settings
from app.database import replace_document_chunks, similarity_search

logger = logging.getLogger("fincore.rag")

_SECTION_RE = re.compile(r"^SECCI[ÓO]N\s+\d+\..*$", re.MULTILINE)
_ARTICLE_RE = re.compile(r"^Art[íi]culo\s+\d+\.\d+.*$", re.MULTILINE)


@lru_cache
def get_embeddings() -> OpenAIEmbeddings:
    s = get_settings()
    return OpenAIEmbeddings(model=s.embedding_model, api_key=s.openai_api_key)


def _headers_index(text: str, pattern: re.Pattern[str]) -> tuple[list[int], list[str]]:
    positions, titles = [], []
    for m in pattern.finditer(text):
        positions.append(m.start())
        titles.append(m.group(0).strip())
    return positions, titles


def _header_at(offset: int, positions: list[int], titles: list[str]) -> str | None:
    i = bisect.bisect_right(positions, offset) - 1
    return titles[i] if i >= 0 else None


def build_chunks(text: str, chunk_size: int, chunk_overlap: int) -> list[dict[str, Any]]:
    """Divide el documento y anota a cada fragmento su sección y artículo de origen."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n\n", "\n\n", "\n", ". ", " ", ""],
        add_start_index=True,
    )
    docs = splitter.create_documents([text])
    sec_pos, sec_titles = _headers_index(text, _SECTION_RE)
    art_pos, art_titles = _headers_index(text, _ARTICLE_RE)

    chunks: list[dict[str, Any]] = []
    for i, doc in enumerate(docs):
        start = int(doc.metadata.get("start_index", 0))
        section = _header_at(start, sec_pos, sec_titles)
        # Se busca el artículo vigente al final del chunk inicial para mayor precisión
        article = _header_at(start + min(len(doc.page_content), 200), art_pos, art_titles)
        content = doc.page_content.strip()
        # Se antepone el contexto jerárquico para mejorar la calidad del embedding
        header = " > ".join(h for h in (section, article) if h)
        chunks.append(
            {
                "chunk_index": i,
                "section": section,
                "content": content,
                "embed_text": f"{header}\n{content}" if header else content,
                "metadata": {"article": article, "start_index": start, "chars": len(content)},
            }
        )
    return chunks


def ingest_policies(
    path: str | None = None,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> dict[str, Any]:
    """Lee el archivo de políticas, genera embeddings y los guarda en pgvector."""
    s = get_settings()
    file_path = Path(path or s.policies_path)
    if not file_path.is_file():
        raise FileNotFoundError(f"No existe el archivo de políticas: {file_path}")

    text = file_path.read_text(encoding="utf-8")
    chunks = build_chunks(text, chunk_size or s.chunk_size, chunk_overlap or s.chunk_overlap)
    if not chunks:
        raise ValueError("El documento no generó fragmentos.")

    vectors = get_embeddings().embed_documents([c["embed_text"] for c in chunks])
    for c, v in zip(chunks, vectors):
        c["embedding"] = v

    stored = replace_document_chunks(file_path.name, chunks)
    logger.info("Ingestados %s chunks de %s", stored, file_path.name)
    return {
        "source": file_path.name,
        "characters": len(text),
        "chunks_indexed": stored,
        "embedding_model": s.embedding_model,
        "sections_detected": sorted({c["section"] for c in chunks if c["section"]}),
    }


def retrieve(query: str, k: int | None = None) -> list[dict[str, Any]]:
    """Recupera los k fragmentos más similares a la consulta."""
    s = get_settings()
    vector = get_embeddings().embed_query(query)
    results = similarity_search(vector, k or s.rag_top_k)
    for r in results:
        meta = r.get("metadata") or {}
        r["article"] = meta.get("article")
    return results
