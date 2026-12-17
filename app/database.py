"""
Capa de acceso a PostgreSQL + guardrails de seguridad para Text-to-SQL.

Defensa en profundidad para las consultas generadas por el LLM:
  1. Validación léxica: sólo SELECT/WITH, sin comentarios, sin múltiples
     sentencias, sin palabras clave ni funciones peligrosas.
  2. Validación sintáctica (AST con sqlglot): una única sentencia cuya raíz es
     SELECT/UNION, sin nodos DML/DDL en ninguna parte del árbol y sólo sobre
     tablas de una lista blanca.
  3. Ejecución con un rol PostgreSQL que sólo tiene permisos SELECT, dentro de
     una transacción READ ONLY, con statement_timeout y límite de filas.
"""

from __future__ import annotations

import datetime as dt
import logging
import re
import uuid
from contextlib import contextmanager
from decimal import Decimal
from typing import Any, Iterator

import sqlglot
from pgvector.psycopg import register_vector
from psycopg import Connection
from psycopg.errors import Error as PsycopgError
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool
from sqlglot import exp
from sqlglot.errors import ParseError

from app.config import get_settings

logger = logging.getLogger("fincore.database")

# ---------------------------------------------------------------------------
# Esquema expuesto al agente Text-to-SQL
# ---------------------------------------------------------------------------
ALLOWED_TABLES: frozenset[str] = frozenset(
    {"clientes", "cuentas", "creditos", "transacciones", "v_perfil_riesgo_cliente"}
)

SCHEMA_DESCRIPTION = """
Tabla clientes (un registro por cliente persona natural)
  cliente_id SERIAL PK, rut VARCHAR, nombre VARCHAR, apellido VARCHAR (ambos apellidos, ej. 'Rojas Fuentes'),
  fecha_nacimiento DATE, email VARCHAR, telefono VARCHAR, ciudad VARCHAR, ocupacion VARCHAR,
  tipo_contrato VARCHAR ('indefinido'|'plazo_fijo'|'independiente'|'pensionado'),
  antiguedad_laboral_meses INT, ingreso_mensual NUMERIC (renta líquida mensual CLP),
  score_crediticio INT (escala 1-999), en_dicom BOOLEAN (morosidad en boletín comercial),
  es_pep BOOLEAN (persona expuesta políticamente), segmento VARCHAR ('masivo'|'preferente'|'premium'),
  fecha_alta DATE (fecha en que se hizo cliente del banco)

Tabla cuentas
  cuenta_id SERIAL PK, cliente_id INT FK -> clientes, numero_cuenta VARCHAR,
  tipo_cuenta VARCHAR ('corriente'|'vista'|'ahorro'|'tarjeta_credito'), moneda CHAR(3) ('CLP'),
  saldo NUMERIC (para tarjeta_credito = deuda utilizada), cupo_aprobado NUMERIC (sólo tarjetas),
  estado VARCHAR ('activa'|'bloqueada'|'cerrada'), fecha_apertura DATE

Tabla creditos
  credito_id SERIAL PK, cliente_id INT FK -> clientes,
  tipo_credito VARCHAR ('consumo'|'hipotecario'|'automotriz'), monto_original NUMERIC,
  saldo_pendiente NUMERIC, tasa_anual NUMERIC (%), plazo_meses INT, cuota_mensual NUMERIC,
  fecha_otorgamiento DATE, dias_mora INT, estado VARCHAR ('vigente'|'pagado'|'castigado')

Tabla transacciones
  transaccion_id BIGSERIAL PK, cuenta_id INT FK -> cuentas, fecha TIMESTAMP,
  tipo VARCHAR ('abono'|'cargo'),
  categoria VARCHAR ('remuneracion'|'honorarios'|'pension'|'supermercado'|'combustible'|'restaurantes'|
                     'salud'|'educacion'|'servicios_basicos'|'entretenimiento'|'transporte'|'retail'|
                     'farmacia'|'pago_credito'|'deposito_efectivo'|'transferencia_internacional'|'avance_efectivo'),
  canal VARCHAR ('transferencia'|'tarjeta'|'efectivo'|'pac'|'sucursal'), monto NUMERIC (> 0, siempre positivo),
  descripcion VARCHAR, comercio VARCHAR

Vista v_perfil_riesgo_cliente (RECOMENDADA para evaluar riesgo/elegibilidad; una fila por cliente)
  cliente_id, rut, nombre_completo, edad INT, ocupacion, tipo_contrato, antiguedad_laboral_meses,
  ingreso_mensual, score_crediticio, categoria_riesgo ('A'|'B'|'C'|'D'|'E'), en_dicom, es_pep, segmento,
  creditos_vigentes INT, creditos_castigados INT, total_cuotas_mensuales NUMERIC,
  carga_financiera_pct NUMERIC (cuotas vigentes / ingreso * 100), deuda_total_vigente NUMERIC,
  max_dias_mora INT

Relaciones: clientes 1-N cuentas, clientes 1-N creditos, cuentas 1-N transacciones.
""".strip()

# ---------------------------------------------------------------------------
# Guardrails
# ---------------------------------------------------------------------------
FORBIDDEN_KEYWORDS: tuple[str, ...] = (
    "INSERT", "UPDATE", "DELETE", "DROP", "ALTER", "TRUNCATE", "CREATE", "GRANT",
    "REVOKE", "MERGE", "UPSERT", "COPY", "CALL", "DO", "EXECUTE", "EXEC", "PREPARE",
    "DEALLOCATE", "VACUUM", "ANALYZE", "REINDEX", "CLUSTER", "LOCK", "COMMENT",
    "SET", "RESET", "LISTEN", "NOTIFY", "UNLISTEN", "LOAD", "DISCARD", "REFRESH",
    "SECURITY", "IMPORT", "ATTACH", "DETACH", "INTO", "BEGIN", "COMMIT", "ROLLBACK",
    "SAVEPOINT", "RELEASE", "CHECKPOINT", "OWNER", "RENAME",
)

_FORBIDDEN_KEYWORDS_RE = re.compile(r"\b(" + "|".join(FORBIDDEN_KEYWORDS) + r")\b", re.IGNORECASE)

# Funciones con efectos secundarios, acceso a archivos/red o denegación de servicio.
_FORBIDDEN_FUNCTIONS_RE = re.compile(
    r"\b(pg_\w+|lo_\w+|dblink\w*|set_config|current_setting|query_to_xml\w*|"
    r"txid_\w+|nextval|setval|currval|version)\s*\(",
    re.IGNORECASE,
)

_FORBIDDEN_SCHEMAS_RE = re.compile(r"\b(pg_catalog|information_schema|pg_toast)\b", re.IGNORECASE)
_ROW_LOCK_RE = re.compile(r"\bFOR\s+(NO\s+KEY\s+)?(UPDATE|SHARE|KEY\s+SHARE)\b", re.IGNORECASE)
_STRING_LITERAL_RE = re.compile(r"'(?:[^']|'')*'")
_CODE_FENCE_RE = re.compile(r"^```(?:sql)?\s*|\s*```$", re.IGNORECASE)

MAX_QUERY_LENGTH = 5000


def _forbidden_ast_nodes() -> tuple[type, ...]:
    """Clases de nodos DML/DDL de sqlglot (los nombres varían entre versiones)."""
    names = (
        "Insert", "Update", "Delete", "Drop", "Create", "Alter", "AlterTable",
        "Command", "Into", "Merge", "TruncateTable", "Grant", "Set", "Use",
        "Transaction", "Commit", "Rollback", "LoadData", "Copy", "Pragma",
    )
    return tuple(getattr(exp, n) for n in names if hasattr(exp, n))


_FORBIDDEN_AST_NODES = _forbidden_ast_nodes()
_ALLOWED_ROOTS: tuple[type, ...] = tuple(
    getattr(exp, n) for n in ("Select", "Union", "Intersect", "Except") if hasattr(exp, n)
)


class SQLGuardrailError(ValueError):
    """La consulta fue bloqueada por las reglas de seguridad."""


class SQLExecutionError(RuntimeError):
    """La consulta era segura pero PostgreSQL devolvió un error al ejecutarla."""


def validate_sql(query: str, allowed_tables: frozenset[str] = ALLOWED_TABLES) -> str:
    """
    Valida que `query` sea una única consulta de SOLO LECTURA sobre tablas permitidas.

    Devuelve la consulta normalizada (sin fences ni ';' final) lista para ejecutar.
    Lanza SQLGuardrailError con el motivo del bloqueo en cualquier otro caso.
    """
    if not isinstance(query, str) or not query.strip():
        raise SQLGuardrailError("La consulta está vacía.")

    sql = _CODE_FENCE_RE.sub("", query.strip()).strip()
    sql = re.sub(r";\s*$", "", sql).strip()

    if len(sql) > MAX_QUERY_LENGTH:
        raise SQLGuardrailError(f"La consulta supera el largo máximo de {MAX_QUERY_LENGTH} caracteres.")
    if "\x00" in sql:
        raise SQLGuardrailError("La consulta contiene caracteres nulos.")

    # Se analizan las palabras clave con los literales de texto enmascarados para
    # no bloquear valores legítimos como WHERE descripcion = 'Pago cuota'.
    masked = _STRING_LITERAL_RE.sub("''", sql)

    if "--" in masked or "/*" in masked or "*/" in masked:
        raise SQLGuardrailError("No se permiten comentarios SQL (posible ofuscación).")
    if ";" in masked:
        raise SQLGuardrailError("Sólo se permite una única sentencia SQL.")
    if "$" in masked:
        raise SQLGuardrailError("No se permiten dollar-quoting ni parámetros posicionales.")
    if "\\" in masked:
        raise SQLGuardrailError("No se permiten meta-comandos ni secuencias de escape.")

    head = masked.lstrip("( \n\t").upper()
    if not (head.startswith("SELECT") or head.startswith("WITH")):
        raise SQLGuardrailError("Sólo se permiten consultas de lectura que comiencen con SELECT o WITH.")

    kw = _FORBIDDEN_KEYWORDS_RE.search(masked)
    if kw:
        raise SQLGuardrailError(f"Palabra clave prohibida detectada: {kw.group(1).upper()}.")
    if _ROW_LOCK_RE.search(masked):
        raise SQLGuardrailError("No se permiten bloqueos de filas (FOR UPDATE/SHARE).")
    fn = _FORBIDDEN_FUNCTIONS_RE.search(masked)
    if fn:
        raise SQLGuardrailError(f"Función no permitida: {fn.group(1)}().")
    if _FORBIDDEN_SCHEMAS_RE.search(masked):
        raise SQLGuardrailError("No se permite consultar catálogos del sistema.")

    # --- Validación estructural con AST ---
    try:
        statements = [s for s in sqlglot.parse(sql, read="postgres") if s is not None]
    except ParseError as e:
        raise SQLGuardrailError(f"SQL inválido o no parseable: {str(e).splitlines()[0]}") from e

    if len(statements) != 1:
        raise SQLGuardrailError("Sólo se permite una única sentencia SQL.")

    tree = statements[0]
    if not isinstance(tree, _ALLOWED_ROOTS):
        raise SQLGuardrailError(f"Tipo de sentencia no permitido: {type(tree).__name__}.")

    bad = next(iter(tree.find_all(*_FORBIDDEN_AST_NODES)), None)
    if bad is not None:
        raise SQLGuardrailError(f"Operación no permitida dentro de la consulta: {type(bad).__name__}.")

    cte_names = {cte.alias_or_name.lower() for cte in tree.find_all(exp.CTE)}
    for table in tree.find_all(exp.Table):
        name = (table.name or "").lower()
        schema = (table.db or "").lower()
        if schema and schema != "public":
            raise SQLGuardrailError(f"Esquema no permitido: {schema}.")
        if name in cte_names:
            continue
        if name not in allowed_tables:
            raise SQLGuardrailError(
                f"Tabla no permitida: '{name or table.sql()}'. Permitidas: {', '.join(sorted(allowed_tables))}."
            )

    return sql


# ---------------------------------------------------------------------------
# Pools de conexión
# ---------------------------------------------------------------------------
_admin_pool: ConnectionPool | None = None
_reader_pool: ConnectionPool | None = None


def _configure_admin(conn: Connection) -> None:
    register_vector(conn)


def init_pools() -> None:
    """Abre los pools: admin (ingesta/RAG) y reader (Text-to-SQL, sólo lectura)."""
    global _admin_pool, _reader_pool
    settings = get_settings()
    if _admin_pool is None:
        _admin_pool = ConnectionPool(
            settings.database_url, min_size=1, max_size=5,
            kwargs={"autocommit": True},  # las escrituras usan conn.transaction() explícito
            configure=_configure_admin, open=True, name="fincore-admin",
        )
        _admin_pool.wait(timeout=30)
    if _reader_pool is None:
        _reader_pool = ConnectionPool(
            settings.readonly_database_url, min_size=1, max_size=5,
            open=True, name="fincore-reader",
        )
        _reader_pool.wait(timeout=30)
    logger.info("Pools de conexión PostgreSQL inicializados.")


def close_pools() -> None:
    global _admin_pool, _reader_pool
    for pool in (_admin_pool, _reader_pool):
        if pool is not None:
            pool.close()
    _admin_pool = _reader_pool = None


@contextmanager
def admin_connection() -> Iterator[Connection]:
    if _admin_pool is None:
        init_pools()
    assert _admin_pool is not None
    with _admin_pool.connection() as conn:
        yield conn


@contextmanager
def reader_connection() -> Iterator[Connection]:
    if _reader_pool is None:
        init_pools()
    assert _reader_pool is not None
    with _reader_pool.connection() as conn:
        yield conn


def check_database() -> dict[str, Any]:
    """Healthcheck: conectividad, extensión vector y número de chunks indexados."""
    with admin_connection() as conn, conn.cursor() as cur:
        cur.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
        row = cur.fetchone()
        cur.execute("SELECT COUNT(*) FROM document_chunks")
        chunks = cur.fetchone()[0]
    return {"database": "ok", "pgvector": row[0] if row else None, "indexed_chunks": chunks}


# ---------------------------------------------------------------------------
# Ejecución segura de SQL
# ---------------------------------------------------------------------------
def _to_jsonable(value: Any) -> Any:
    if isinstance(value, Decimal):
        return int(value) if value == value.to_integral_value() else float(value)
    if isinstance(value, (dt.datetime, dt.date, dt.time)):
        return value.isoformat()
    if isinstance(value, uuid.UUID):
        return str(value)
    if isinstance(value, (bytes, memoryview)):
        return "<binary>"
    return value


def execute_readonly_query(query: str, max_rows: int | None = None) -> dict[str, Any]:
    """
    Valida con guardrails y ejecuta la consulta con el rol de solo lectura.

    Returns: {"query", "columns", "rows", "row_count", "truncated"}
    Raises:  SQLGuardrailError (bloqueada) | SQLExecutionError (error de Postgres)
    """
    settings = get_settings()
    safe_sql = validate_sql(query)
    limit = max_rows or settings.sql_max_rows

    with reader_connection() as conn:
        try:
            with conn.cursor(row_factory=dict_row) as cur:
                cur.execute("SET TRANSACTION READ ONLY")
                cur.execute("SELECT set_config('statement_timeout', %s, true)", (str(settings.sql_timeout_ms),))
                cur.execute(safe_sql)
                columns = [d.name for d in cur.description] if cur.description else []
                fetched = cur.fetchmany(limit + 1)
        except PsycopgError as e:
            conn.rollback()
            msg = (getattr(e.diag, "message_primary", None) or str(e)).strip()
            raise SQLExecutionError(msg) from e
        else:
            conn.rollback()  # nunca se confirma nada: la transacción es sólo de lectura

    truncated = len(fetched) > limit
    rows = [{k: _to_jsonable(v) for k, v in r.items()} for r in fetched[:limit]]
    return {
        "query": safe_sql,
        "columns": columns,
        "rows": rows,
        "row_count": len(rows),
        "truncated": truncated,
    }


# ---------------------------------------------------------------------------
# Operaciones vectoriales (RAG)
# ---------------------------------------------------------------------------
def replace_document_chunks(source: str, chunks: list[dict[str, Any]]) -> int:
    """Reemplaza de forma atómica todos los chunks de un documento."""
    import numpy as np
    from psycopg.types.json import Jsonb

    with admin_connection() as conn:
        with conn.transaction(), conn.cursor() as cur:
            cur.execute("DELETE FROM document_chunks WHERE source = %s", (source,))
            cur.executemany(
                """
                INSERT INTO document_chunks (source, chunk_index, section, content, metadata, embedding)
                VALUES (%s, %s, %s, %s, %s, %s)
                """,
                [
                    (
                        source,
                        c["chunk_index"],
                        c.get("section"),
                        c["content"],
                        Jsonb(c.get("metadata", {})),
                        np.asarray(c["embedding"], dtype=np.float32),
                    )
                    for c in chunks
                ],
            )
    return len(chunks)


def similarity_search(embedding: list[float], k: int) -> list[dict[str, Any]]:
    """Búsqueda por similitud coseno en pgvector."""
    import numpy as np

    vector = np.asarray(embedding, dtype=np.float32)
    with admin_connection() as conn, conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            """
            SELECT source, chunk_index, section, content, metadata,
                   1 - (embedding <=> %s) AS similarity
            FROM document_chunks
            ORDER BY embedding <=> %s
            LIMIT %s
            """,
            (vector, vector, k),
        )
        rows = cur.fetchall()
    for r in rows:
        r["similarity"] = round(float(r["similarity"]), 4)
    return rows


def count_chunks() -> int:
    with admin_connection() as conn, conn.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM document_chunks")
        return int(cur.fetchone()[0])
