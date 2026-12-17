"""Tests de los guardrails Text-to-SQL (no requieren base de datos ni OpenAI)."""

import pytest

from app.database import SQLGuardrailError, validate_sql

SAFE_QUERIES = [
    "SELECT * FROM clientes",
    "select nombre, ingreso_mensual from clientes where ciudad = 'Santiago' order by ingreso_mensual desc limit 5;",
    "```sql\nSELECT COUNT(*) FROM transacciones\n```",
    """WITH gastos AS (
           SELECT cu.cliente_id, SUM(t.monto) AS total
           FROM transacciones t JOIN cuentas cu ON cu.cuenta_id = t.cuenta_id
           WHERE t.tipo = 'cargo' AND t.fecha >= CURRENT_DATE - INTERVAL '90 days'
           GROUP BY cu.cliente_id)
       SELECT c.nombre, g.total FROM gastos g JOIN clientes c USING (cliente_id) ORDER BY g.total DESC LIMIT 3""",
    "SELECT * FROM v_perfil_riesgo_cliente WHERE nombre_completo ILIKE '%benjamin%'",
    "SELECT descripcion FROM transacciones WHERE descripcion = 'Pago update; drop table x'",
    "SELECT nombre FROM clientes UNION SELECT numero_cuenta FROM cuentas",
    "SELECT replace(rut, '.', '') AS rut_limpio FROM public.clientes",
]

BLOCKED_QUERIES = [
    "DROP TABLE clientes",
    "DELETE FROM transacciones",
    "UPDATE cuentas SET saldo = 0",
    "INSERT INTO clientes (nombre) VALUES ('x')",
    "ALTER TABLE clientes ADD COLUMN x int",
    "TRUNCATE transacciones",
    "SELECT 1; DROP TABLE clientes",
    "SELECT * FROM clientes -- comentario",
    "SELECT * FROM clientes /* oculto */",
    "SELECT * INTO copia FROM clientes",
    "WITH d AS (DELETE FROM clientes RETURNING *) SELECT * FROM d",
    "SELECT pg_sleep(10)",
    "SELECT pg_read_file('/etc/passwd')",
    "SELECT * FROM pg_catalog.pg_user",
    "SELECT * FROM information_schema.tables",
    "SELECT * FROM document_chunks",
    "SELECT * FROM clientes FOR UPDATE",
    "GRANT ALL ON clientes TO public",
    "COPY clientes TO '/tmp/x.csv'",
    "SELECT set_config('statement_timeout', '0', false)",
    "DO $$ BEGIN PERFORM 1; END $$",
    "EXPLAIN ANALYZE DELETE FROM clientes",
    "CREATE TABLE x AS SELECT * FROM clientes",
    "",
    "   ",
]


@pytest.mark.parametrize("query", SAFE_QUERIES)
def test_safe_queries_are_allowed(query):
    normalized = validate_sql(query)
    assert normalized.upper().lstrip("( \n").startswith(("SELECT", "WITH"))
    assert not normalized.rstrip().endswith(";")


@pytest.mark.parametrize("query", BLOCKED_QUERIES)
def test_dangerous_queries_are_blocked(query):
    with pytest.raises(SQLGuardrailError):
        validate_sql(query)
