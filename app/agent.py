"""
Grafo agéntico híbrido (LangGraph).

                       ┌──────────────┐
                       │    router    │  clasifica: sql | rag | hybrid
                       └──────┬───────┘
                 sql │        │ hybrid (en paralelo)   │ rag
             ┌───────▼──┐     │                  ┌─────▼──────┐
             │sql_agent │◄────┴─────────────────►│ rag_agent  │
             └───────┬──┘                        └─────┬──────┘
                     └──────────►┌────────────┐◄───────┘
                                 │ synthesize │
                                 └─────┬──────┘
                                      END
"""

from __future__ import annotations

import json
import logging
import operator
import time
from functools import lru_cache
from typing import Annotated, Any, Literal, Optional, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from app.config import get_settings
from app.llm import get_chat_model
from app.database import (
    SCHEMA_DESCRIPTION,
    SQLExecutionError,
    SQLGuardrailError,
    execute_readonly_query,
)
from app.rag import retrieve

logger = logging.getLogger("fincore.agent")

Route = Literal["sql", "rag", "hybrid"]


# ---------------------------------------------------------------------------
# Estado del grafo
# ---------------------------------------------------------------------------
class AgentState(TypedDict, total=False):
    question: str
    # router
    route: Route
    route_reasoning: str
    sql_question: str
    rag_question: str
    # sql_agent
    sql_query: Optional[str]
    sql_columns: list[str]
    sql_rows: list[dict[str, Any]]
    sql_row_count: int
    sql_truncated: bool
    sql_error: Optional[str]
    sql_blocked: bool
    sql_attempts: int
    # rag_agent
    rag_chunks: list[dict[str, Any]]
    # synthesize
    answer: str
    # traza acumulativa (reducer => admite escrituras desde nodos paralelos)
    trace: Annotated[list[dict[str, Any]], operator.add]


# ---------------------------------------------------------------------------
# Salidas estructuradas
# ---------------------------------------------------------------------------
class RouteDecision(BaseModel):
    route: Route = Field(
        description=(
            "'sql' si la pregunta sólo requiere datos de clientes/cuentas/créditos/transacciones; "
            "'rag' si sólo requiere conocer políticas, reglas o normativa; "
            "'hybrid' si requiere cruzar datos de un cliente con las políticas "
            "(elegibilidad, aprobación, veredicto de riesgo, cumplimiento de requisitos, alertas de compliance)."
        )
    )
    reasoning: str = Field(description="Justificación breve de la decisión (1-2 frases).")
    sql_question: str = Field(
        default="",
        description="Para 'sql' o 'hybrid': pregunta autocontenida que indique exactamente qué datos obtener de la base.",
    )
    rag_question: str = Field(
        default="",
        description="Para 'rag' o 'hybrid': consulta de búsqueda semántica sobre las políticas (requisitos, umbrales, artículos).",
    )


class SQLGeneration(BaseModel):
    query: str = Field(description="Una única consulta PostgreSQL de solo lectura (SELECT o WITH ... SELECT), sin ';' ni comentarios.")
    explanation: str = Field(description="Qué hace la consulta, en una frase.")


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------
ROUTER_PROMPT = """Eres el enrutador de FinCore, un asistente bancario interno.
Fuentes disponibles:
1) Base de datos relacional (PostgreSQL) con clientes, cuentas, créditos y transacciones.
2) Manual de políticas de crédito (consumo e hipotecario) y de cumplimiento normativo (PLA/FT, PEP, UAF, KYC).

Decide la ruta:
- sql: preguntas factuales/analíticas sobre datos (saldos, montos, conteos, rankings, listados, movimientos).
- rag: preguntas sobre reglas, requisitos, umbrales, definiciones o procedimientos de la política.
- hybrid: preguntas que piden evaluar a uno o más clientes contra la política (¿es elegible?, ¿se aprueba?,
  veredicto de riesgo, ¿cumple requisitos?, ¿hay señales de alerta de lavado?).

Para 'hybrid', en sql_question pide el perfil completo de riesgo del cliente (edad, contrato, antigüedad,
ingreso, score, DICOM, PEP, cuotas, carga financiera, mora, créditos castigados) y, si es relevante para
compliance, sus movimientos atípicos (efectivo, transferencias internacionales, avances).
En rag_question resume qué reglas de la política se deben buscar."""

SQL_PROMPT = """Eres un experto en PostgreSQL 16 que traduce preguntas de negocio bancario a SQL.

ESQUEMA DISPONIBLE (sólo puedes usar estas tablas/vistas):
{schema}

REGLAS OBLIGATORIAS:
- Genera exactamente UNA consulta de SOLO LECTURA (SELECT o WITH ... SELECT). Nunca INSERT, UPDATE, DELETE,
  DROP, ALTER, CREATE, TRUNCATE, GRANT ni ninguna otra sentencia que modifique datos o estructura.
- Sin comentarios, sin ';', sin funciones de sistema (pg_*), sin catálogos del sistema.
- Para buscar personas por nombre usa ILIKE con comodines sobre nombre y apellido
  (ej: c.nombre ILIKE '%camila%' AND c.apellido ILIKE '%rojas%'), o nombre_completo en la vista.
- Para evaluar riesgo/elegibilidad prioriza la vista v_perfil_riesgo_cliente.
- Para fechas relativas usa CURRENT_DATE e INTERVAL (ej: fecha >= CURRENT_DATE - INTERVAL '90 days').
- Los montos están en CLP. Redondea porcentajes con ROUND(x::numeric, 2).
- Usa alias de columna descriptivos en español.
- Si el resultado puede ser grande, agrega ORDER BY y LIMIT 50.
- Si la pregunta pide modificar o borrar datos, NO lo hagas: genera una consulta SELECT que muestre
  los datos involucrados."""

SYNTH_PROMPT = """Eres FinCore Assistant, analista senior de riesgo de crédito y cumplimiento de un banco chileno.
Responde SIEMPRE en español, de forma profesional, precisa y auditable.

Reglas:
- Usa EXCLUSIVAMENTE la información entregada en el contexto (resultados SQL y fragmentos de política).
  Nunca inventes cifras, clientes ni artículos. Si falta información, dilo explícitamente.
- Formatea montos en CLP con separador de miles (ej: $1.350.000).
- Cita la política indicando el artículo (ej: "Art. 2.4") cuando la uses.
- Si la consulta SQL fue bloqueada por los guardrails de seguridad, explica que el sistema solo permite
  consultas de lectura y no ejecutes ni sugieras la operación.

Formato según el tipo de pregunta:
- SQL: respuesta directa con los datos clave; usa una tabla markdown si hay varias filas.
- RAG: explica la regla de forma clara, con viñetas para los requisitos y sus umbrales.
- HÍBRIDA (evaluación de cliente): usa exactamente esta estructura:
  ### Perfil del cliente
  (datos relevantes obtenidos de la base)
  ### Evaluación contra la política
  | Criterio | Valor del cliente | Requisito de la política | Artículo | Resultado |
  (Resultado: ✅ Cumple / ⚠️ Revisión / ❌ No cumple)
  ### Veredicto: APROBADO | REQUIERE REVISIÓN | RECHAZADO
  (aplica el Art. 4.1: cualquier criterio excluyente incumplido => RECHAZADO; sin excluyentes pero con
  alguno en zona de revisión o cliente PEP o alertas de compliance => REQUIERE REVISIÓN; todo cumple => APROBADO)
  ### Fundamento y recomendaciones
  (2-4 viñetas con el razonamiento y próximos pasos para el analista humano)"""


# ---------------------------------------------------------------------------
# LLM (inicialización perezosa: la API arranca aunque no haya API key).
# Proveedor configurable con LLM_PROVIDER (openai | gemini), ver app/llm.py
# ---------------------------------------------------------------------------
def _llm():
    return get_chat_model()


def _trace(step: str, started: float, **data: Any) -> list[dict[str, Any]]:
    return [{"step": step, "ms": round((time.perf_counter() - started) * 1000), **data}]


# ---------------------------------------------------------------------------
# Nodos
# ---------------------------------------------------------------------------
def router_node(state: AgentState) -> dict[str, Any]:
    t0 = time.perf_counter()
    question = state["question"]
    decision: RouteDecision = _llm().with_structured_output(RouteDecision).invoke(
        [SystemMessage(content=ROUTER_PROMPT), HumanMessage(content=question)]
    )
    logger.info("Router -> %s | %s", decision.route, decision.reasoning)
    return {
        "route": decision.route,
        "route_reasoning": decision.reasoning,
        "sql_question": decision.sql_question.strip() or question,
        "rag_question": decision.rag_question.strip() or question,
        "trace": _trace("router", t0, route=decision.route, reasoning=decision.reasoning),
    }


def sql_agent_node(state: AgentState) -> dict[str, Any]:
    """Genera SQL, lo valida con guardrails y lo ejecuta. Se auto-corrige ante errores de ejecución."""
    t0 = time.perf_counter()
    s = get_settings()
    question = state.get("sql_question") or state["question"]
    generator = _llm().with_structured_output(SQLGeneration)
    messages: list[Any] = [
        SystemMessage(content=SQL_PROMPT.format(schema=SCHEMA_DESCRIPTION)),
        HumanMessage(content=f"Pregunta: {question}\nPregunta original del usuario: {state['question']}"),
    ]

    last_query: Optional[str] = None
    last_error: Optional[str] = None
    attempts = 0

    for attempts in range(1, s.sql_max_retries + 2):
        gen: SQLGeneration = generator.invoke(messages)
        last_query = gen.query
        try:
            result = execute_readonly_query(gen.query)
        except SQLGuardrailError as e:
            # Un bloqueo de seguridad NO se reintenta: se reporta como evento de seguridad.
            logger.warning("GUARDRAIL BLOCK | %s | query=%s", e, gen.query)
            return {
                "sql_query": gen.query,
                "sql_columns": [],
                "sql_rows": [],
                "sql_row_count": 0,
                "sql_truncated": False,
                "sql_error": f"Consulta bloqueada por guardrails de seguridad: {e}",
                "sql_blocked": True,
                "sql_attempts": attempts,
                "trace": _trace("sql_agent", t0, attempts=attempts, blocked=True, error=str(e)),
            }
        except SQLExecutionError as e:
            last_error = str(e)
            logger.info("SQL intento %s falló: %s", attempts, last_error)
            messages.append(
                HumanMessage(
                    content=(
                        f"La consulta anterior falló.\nSQL: {gen.query}\nError de PostgreSQL: {last_error}\n"
                        "Corrige la consulta respetando el esquema y las reglas."
                    )
                )
            )
            continue

        return {
            "sql_query": result["query"],
            "sql_columns": result["columns"],
            "sql_rows": result["rows"],
            "sql_row_count": result["row_count"],
            "sql_truncated": result["truncated"],
            "sql_error": None,
            "sql_blocked": False,
            "sql_attempts": attempts,
            "trace": _trace("sql_agent", t0, attempts=attempts, rows=result["row_count"], query=result["query"]),
        }

    return {
        "sql_query": last_query,
        "sql_columns": [],
        "sql_rows": [],
        "sql_row_count": 0,
        "sql_truncated": False,
        "sql_error": f"No fue posible ejecutar la consulta tras {attempts} intentos: {last_error}",
        "sql_blocked": False,
        "sql_attempts": attempts,
        "trace": _trace("sql_agent", t0, attempts=attempts, error=last_error),
    }


def rag_agent_node(state: AgentState) -> dict[str, Any]:
    t0 = time.perf_counter()
    query = state.get("rag_question") or state["question"]
    chunks = retrieve(query)
    return {
        "rag_chunks": chunks,
        "trace": _trace(
            "rag_agent", t0, query=query, chunks=len(chunks),
            top_similarity=chunks[0]["similarity"] if chunks else None,
        ),
    }


def _format_sql_context(state: AgentState) -> str:
    if state.get("sql_query") is None and not state.get("sql_error"):
        return ""
    parts = [f"Consulta ejecutada:\n{state.get('sql_query')}"]
    if state.get("sql_error"):
        parts.append(f"ERROR: {state['sql_error']}")
    else:
        rows = state.get("sql_rows", [])
        parts.append(f"Filas devueltas: {state.get('sql_row_count', 0)}"
                     + (" (resultado truncado)" if state.get("sql_truncated") else ""))
        payload = json.dumps(rows[:60], ensure_ascii=False, default=str)
        parts.append(f"Resultados (JSON):\n{payload[:15000]}")
    return "\n".join(parts)


def _format_rag_context(state: AgentState) -> str:
    chunks = state.get("rag_chunks")
    if chunks is None:
        return ""
    if not chunks:
        return ("No se encontraron fragmentos de política. Es probable que el documento no haya sido "
                "ingestado: ejecutar POST /ingest.")
    blocks = []
    for i, c in enumerate(chunks, 1):
        ref = " > ".join(x for x in (c.get("section"), c.get("article")) if x)
        blocks.append(f"[{i}] ({ref}; similitud {c['similarity']})\n{c['content']}")
    return "\n\n".join(blocks)


def synthesize_node(state: AgentState) -> dict[str, Any]:
    t0 = time.perf_counter()
    route = state.get("route", "sql")
    context = [f"TIPO DE PREGUNTA: {route.upper()}", f"PREGUNTA DEL USUARIO: {state['question']}"]
    sql_ctx = _format_sql_context(state)
    rag_ctx = _format_rag_context(state)
    if sql_ctx:
        context.append(f"=== DATOS DE LA BASE (Text-to-SQL) ===\n{sql_ctx}")
    if rag_ctx:
        context.append(f"=== FRAGMENTOS DE POLÍTICA (RAG) ===\n{rag_ctx}")

    response = _llm().invoke(
        [SystemMessage(content=SYNTH_PROMPT), HumanMessage(content="\n\n".join(context))]
    )
    content = response.content
    if isinstance(content, list):  # algunos proveedores devuelven bloques de contenido
        content = "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
    return {"answer": str(content).strip(), "trace": _trace("synthesize", t0)}


# ---------------------------------------------------------------------------
# Construcción del grafo
# ---------------------------------------------------------------------------
def route_after_router(state: AgentState) -> list[str]:
    route = state.get("route")
    if route == "sql":
        return ["sql_agent"]
    if route == "rag":
        return ["rag_agent"]
    return ["sql_agent", "rag_agent"]  # hybrid: fan-out en paralelo


def build_graph():
    graph = StateGraph(AgentState)
    graph.add_node("router", router_node)
    graph.add_node("sql_agent", sql_agent_node)
    graph.add_node("rag_agent", rag_agent_node)
    graph.add_node("synthesize", synthesize_node)

    graph.add_edge(START, "router")
    graph.add_conditional_edges("router", route_after_router, ["sql_agent", "rag_agent"])
    graph.add_edge("sql_agent", "synthesize")
    graph.add_edge("rag_agent", "synthesize")
    graph.add_edge("synthesize", END)
    return graph.compile()


@lru_cache
def get_agent():
    return build_graph()


def run_agent(question: str) -> AgentState:
    return get_agent().invoke({"question": question, "trace": []})
