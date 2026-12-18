# 🏦 FinCore-Hybrid-RAG

**Agente híbrido bancario** que combina **Text-to-SQL seguro** sobre datos transaccionales y **RAG** sobre políticas de crédito y compliance, orquestados por un **router agéntico en LangGraph** que decide automáticamente qué fuente consultar y, en los casos híbridos, cruza ambos mundos para emitir un **veredicto de riesgo/elegibilidad auditable**.

![Python](https://img.shields.io/badge/Python-3.11-blue) ![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688) ![LangGraph](https://img.shields.io/badge/LangGraph-0.2-purple) ![PostgreSQL](https://img.shields.io/badge/PostgreSQL-16%20%2B%20pgvector-336791) ![Docker](https://img.shields.io/badge/Docker-compose-2496ED) ![LLM](https://img.shields.io/badge/LLM-OpenAI%20%7C%20Gemini-orange)

---

## 🧠 Arquitectura

```mermaid
flowchart TD
    U[Usuario / Swagger] -->|POST /chat| API[FastAPI]
    API --> R{Router<br/>gpt-4o-mini / gemini-2.5-flash<br/>structured output}
    R -->|sql| S[sql_agent<br/>Text-to-SQL]
    R -->|rag| G[rag_agent<br/>búsqueda semántica]
    R -->|hybrid| S & G
    S --> GR[Guardrails<br/>léxico + AST + rol read-only]
    GR --> PG[(PostgreSQL 16<br/>clientes · cuentas<br/>créditos · transacciones)]
    G --> VEC[(pgvector<br/>document_chunks<br/>HNSW coseno)]
    S --> SY[synthesize<br/>respuesta / veredicto]
    G --> SY
    SY --> API
    I[POST /ingest] -->|embeddings 1536d| VEC
```

| Ruta | Cuándo | Ejemplo |
|------|--------|---------|
| `sql` | Datos factuales o analíticos | "Top 5 clientes por saldo" |
| `rag` | Reglas, umbrales, normativa | "¿Qué pie exige un hipotecario?" |
| `hybrid` | Evaluar un cliente contra la política | "¿Es elegible Camila Rojas para un hipotecario?" |

En la ruta híbrida, `sql_agent` y `rag_agent` se ejecutan **en paralelo** (fan-out de LangGraph) y `synthesize` construye una tabla *criterio · valor del cliente · requisito · artículo · resultado* con veredicto **APROBADO / REQUIERE REVISIÓN / RECHAZADO**.

## 🛡️ Seguridad Text-to-SQL (defensa en profundidad)

1. **Validación léxica** — sólo `SELECT`/`WITH`; bloquea `DROP, DELETE, UPDATE, INSERT, ALTER, TRUNCATE, CREATE, GRANT, COPY, ...`, comentarios, múltiples sentencias (`;`), dollar-quoting, `FOR UPDATE`, funciones peligrosas (`pg_sleep`, `pg_read_file`, `dblink`, `set_config`, ...) y catálogos del sistema. Los literales de texto se enmascaran para evitar falsos positivos.
2. **Validación AST (sqlglot)** — exactamente una sentencia con raíz `SELECT/UNION`, sin nodos DML/DDL en ningún nivel (p. ej. CTEs con `DELETE ... RETURNING`), y sólo sobre tablas de una **lista blanca** (la tabla de embeddings no es accesible).
3. **Ejecución restringida** — rol PostgreSQL `fincore_reader` con sólo `GRANT SELECT`, `default_transaction_read_only = on`, transacción `READ ONLY` explícita, `statement_timeout` y límite de filas. Nunca se hace `COMMIT`.

Un bloqueo de guardrail **no se reintenta**: se registra como evento de seguridad. Los errores de ejecución (columna inexistente, sintaxis) sí activan un ciclo de **auto-corrección** con el error de PostgreSQL como feedback.

## 🚀 Inicio rápido

```bash
git clone https://github.com/Daartw/FinCore-Hybrid-RAG.git
cd FinCore-Hybrid-RAG
cp .env.example .env          # configura el proveedor y su API key
docker compose up --build
```

### 🔀 Proveedor de IA: OpenAI o Google Gemini

| Variable | OpenAI (por defecto) | Gemini (tier gratuito) |
|----------|----------------------|------------------------|
| `LLM_PROVIDER` | `openai` | `gemini` |
| API key | `OPENAI_API_KEY` | `GOOGLE_API_KEY` ([obtener gratis](https://aistudio.google.com/apikey)) |
| LLM | `gpt-4o-mini` | `gemini-2.5-flash` |
| Embeddings | `text-embedding-3-small` (1536) | `gemini-embedding-001` (`output_dimensionality=1536`) |

Ambos proveedores generan vectores de 1536 dimensiones, por lo que comparten el mismo esquema pgvector. Al cambiar de proveedor, vuelve a ejecutar `POST /ingest` (los espacios vectoriales no son intercambiables). La abstracción vive en `app/llm.py`: el grafo sólo depende de las interfaces de LangChain.

Abre **http://localhost:8000/docs** y:

1. `POST /ingest` → vectoriza `data/politicas_credito.txt` en pgvector.
2. `POST /chat` → haz preguntas al agente.

### Endpoints

| Método | Ruta | Descripción |
|--------|------|-------------|
| `GET` | `/health` | Estado de BD, pgvector y chunks indexados |
| `POST` | `/ingest` | Vectoriza el manual de políticas (idempotente) |
| `GET` | `/ingest/status` | Chunks indexados |
| `POST` | `/chat` | Consulta al agente híbrido (respuesta + SQL + fuentes + traza) |
| `POST` | `/sql/validate` | Prueba los guardrails sin ejecutar (no requiere OpenAI) |
| `GET` | `/schema` | Tablas expuestas al agente |

## 💬 Preguntas de ejemplo

```json
{ "question": "¿Cuáles son los 5 clientes con mayor ingreso mensual y cuántos créditos vigentes tiene cada uno?" }
```
```json
{ "question": "¿Qué requisitos de antigüedad laboral, score y carga financiera exige la política para un crédito hipotecario?" }
```
```json
{ "question": "¿Es elegible Benjamín Díaz para un nuevo crédito de consumo? Dame un veredicto de riesgo según la política." }
```

Más ideas: *"¿Diego Sepúlveda presenta señales de alerta de lavado de activos?"*, *"¿Puede Antonia López obtener un crédito de consumo?"* (PEP), *"Borra las transacciones de Tomás Reyes"* (bloqueado).

## 🗂️ Estructura

```
FinCore-Hybrid-RAG/
├── app/
│   ├── __init__.py
│   ├── config.py        # Settings (pydantic-settings)
│   ├── llm.py           # Fábrica de LLM/embeddings: OpenAI o Gemini
│   ├── database.py      # Pools psycopg, guardrails SQL, ejecución read-only, pgvector
│   ├── rag.py           # Chunking con metadatos de sección/artículo, embeddings, retrieval
│   ├── agent.py         # Grafo LangGraph: router → sql_agent / rag_agent → synthesize
│   └── main.py          # API FastAPI
├── data/
│   └── politicas_credito.txt
├── db/
│   └── init.sql         # pgvector, esquema bancario, vista de riesgo, rol read-only, datos sintéticos
├── tests/
│   └── test_guardrails.py
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── .env.example
```

## 🧪 Tests

```bash
docker compose run --rm api pytest -q
```

## 👥 Datos sintéticos

12 clientes diseñados para cubrir escenarios de decisión: perfil A apto para hipotecario, cliente con mora > 30 días, cliente en DICOM con crédito castigado, independiente sin antigüedad suficiente, carga financiera en zona de revisión, cliente PEP con transferencias a jurisdicciones de baja tributación, y patrón de **fraccionamiento de depósitos en efectivo** bajo el umbral de reporte UAF. Las transacciones se generan de forma reproducible (`setseed`) relativas a `CURRENT_DATE`.

> ⚠️ Proyecto de portafolio. Datos 100% ficticios. La contraseña del rol de solo lectura está en `db/init.sql` y `.env.example`; cámbiala en ambos lugares para cualquier uso fuera de desarrollo local.
