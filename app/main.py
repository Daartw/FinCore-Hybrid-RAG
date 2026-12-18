"""API FastAPI de FinCore-Hybrid-RAG."""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from typing import Any, Optional

from fastapi import FastAPI, HTTPException, status
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field

from app import __version__
from app.config import get_settings
from app.database import (
    ALLOWED_TABLES,
    SQLGuardrailError,
    check_database,
    close_pools,
    count_chunks,
    init_pools,
    validate_sql,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
logger = logging.getLogger("fincore.api")


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_pools()
    s = get_settings()
    if not s.llm_configured:
        logger.warning("%s no configurada (LLM_PROVIDER=%s): /ingest y /chat responderán 503.",
                       s.api_key_env_name, s.llm_provider)
    yield
    close_pools()


app = FastAPI(
    title="FinCore-Hybrid-RAG",
    version=__version__,
    description=(
        "Agente híbrido bancario (OpenAI o Google Gemini): **Text-to-SQL seguro** sobre PostgreSQL + **RAG** sobre políticas de "
        "crédito y compliance (pgvector), orquestados por un **router agéntico en LangGraph**.\n\n"
        "Flujo recomendado: `POST /ingest` → `POST /chat`."
    ),
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# Esquemas
# ---------------------------------------------------------------------------
class IngestRequest(BaseModel):
    chunk_size: int = Field(default=900, ge=200, le=4000, description="Tamaño de cada fragmento en caracteres.")
    chunk_overlap: int = Field(default=150, ge=0, le=1000, description="Solapamiento entre fragmentos.")


class IngestResponse(BaseModel):
    source: str
    characters: int
    chunks_indexed: int
    embedding_model: str
    sections_detected: list[str]
    elapsed_ms: int


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=2000, examples=[
        "¿Es elegible Benjamín Díaz para un crédito de consumo según la política vigente?"
    ])
    include_trace: bool = Field(default=True, description="Incluir la traza de ejecución del grafo.")


class SourceChunk(BaseModel):
    source: str
    section: Optional[str] = None
    article: Optional[str] = None
    chunk_index: int
    similarity: float
    preview: str


class SQLResult(BaseModel):
    query: Optional[str] = None
    columns: list[str] = []
    rows: list[dict[str, Any]] = []
    row_count: int = 0
    truncated: bool = False
    blocked_by_guardrails: bool = False
    error: Optional[str] = None
    attempts: int = 0


class ChatResponse(BaseModel):
    question: str
    route: str
    route_reasoning: str
    answer: str
    sql: Optional[SQLResult] = None
    sources: list[SourceChunk] = []
    trace: Optional[list[dict[str, Any]]] = None
    latency_ms: int


class SQLValidateRequest(BaseModel):
    query: str = Field(..., examples=["DROP TABLE clientes"])


class SQLValidateResponse(BaseModel):
    allowed: bool
    normalized_query: Optional[str] = None
    reason: Optional[str] = None


def _require_llm() -> None:
    s = get_settings()
    if not s.llm_configured:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(f"{s.api_key_env_name} no configurada (LLM_PROVIDER={s.llm_provider}). "
                    "Defínela en el archivo .env y reinicia: docker compose up -d"),
        )


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    return RedirectResponse(url="/docs")


@app.get("/health", tags=["Sistema"])
def health() -> dict[str, Any]:
    try:
        db = check_database()
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=503, detail=f"Base de datos no disponible: {e}") from e
    s = get_settings()
    return {
        "status": "ok",
        "version": __version__,
        **db,
        "llm_provider": s.llm_provider,
        "llm_configured": s.llm_configured,
        "llm_model": s.active_llm_model,
        "embedding_model": s.active_embedding_model,
    }


@app.post("/ingest", response_model=IngestResponse, tags=["RAG"])
def ingest(body: Optional[IngestRequest] = None) -> IngestResponse:
    """Vectoriza `data/politicas_credito.txt` y lo indexa en pgvector (idempotente: reemplaza la versión previa)."""
    _require_llm()
    from app.rag import ingest_policies

    body = body or IngestRequest()
    if body.chunk_overlap >= body.chunk_size:
        raise HTTPException(status_code=422, detail="chunk_overlap debe ser menor que chunk_size.")
    t0 = time.perf_counter()
    try:
        result = ingest_policies(chunk_size=body.chunk_size, chunk_overlap=body.chunk_overlap)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except Exception as e:  # noqa: BLE001
        logger.exception("Error en la ingesta")
        raise HTTPException(status_code=500, detail=f"Error en la ingesta: {e}") from e
    return IngestResponse(**result, elapsed_ms=round((time.perf_counter() - t0) * 1000))


@app.get("/ingest/status", tags=["RAG"])
def ingest_status() -> dict[str, Any]:
    n = count_chunks()
    return {"indexed_chunks": n, "ready": n > 0}


@app.post("/chat", response_model=ChatResponse, tags=["Agente"])
def chat(body: ChatRequest) -> ChatResponse:
    """Envía una pregunta al agente híbrido. El router decide entre SQL, RAG o ejecución híbrida."""
    _require_llm()
    from app.agent import run_agent

    t0 = time.perf_counter()
    try:
        state = run_agent(body.question)
    except Exception as e:  # noqa: BLE001
        logger.exception("Error ejecutando el agente")
        raise HTTPException(status_code=500, detail=f"Error ejecutando el agente: {e}") from e

    sql_result = None
    if state.get("route") in ("sql", "hybrid"):
        sql_result = SQLResult(
            query=state.get("sql_query"),
            columns=state.get("sql_columns", []),
            rows=state.get("sql_rows", [])[:50],
            row_count=state.get("sql_row_count", 0),
            truncated=state.get("sql_truncated", False),
            blocked_by_guardrails=state.get("sql_blocked", False),
            error=state.get("sql_error"),
            attempts=state.get("sql_attempts", 0),
        )

    sources = [
        SourceChunk(
            source=c["source"],
            section=c.get("section"),
            article=c.get("article"),
            chunk_index=c["chunk_index"],
            similarity=c["similarity"],
            preview=c["content"][:280] + ("…" if len(c["content"]) > 280 else ""),
        )
        for c in state.get("rag_chunks", []) or []
    ]

    return ChatResponse(
        question=body.question,
        route=state.get("route", "unknown"),
        route_reasoning=state.get("route_reasoning", ""),
        answer=state.get("answer", ""),
        sql=sql_result,
        sources=sources,
        trace=state.get("trace") if body.include_trace else None,
        latency_ms=round((time.perf_counter() - t0) * 1000),
    )


@app.post("/sql/validate", response_model=SQLValidateResponse, tags=["Seguridad"])
def sql_validate(body: SQLValidateRequest) -> SQLValidateResponse:
    """Prueba los guardrails Text-to-SQL sin ejecutar la consulta (no requiere OpenAI)."""
    try:
        normalized = validate_sql(body.query)
    except SQLGuardrailError as e:
        return SQLValidateResponse(allowed=False, reason=str(e))
    return SQLValidateResponse(allowed=True, normalized_query=normalized)


@app.get("/schema", tags=["Sistema"])
def schema() -> dict[str, Any]:
    """Tablas expuestas al agente Text-to-SQL."""
    from app.database import SCHEMA_DESCRIPTION

    return {"allowed_tables": sorted(ALLOWED_TABLES), "description": SCHEMA_DESCRIPTION}
