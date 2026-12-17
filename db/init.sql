-- =====================================================================
-- FinCore-Hybrid-RAG :: Inicialización de base de datos
-- PostgreSQL 16 + pgvector
--   1. Extensión vector y tabla de embeddings (RAG)
--   2. Modelo relacional bancario (clientes, cuentas, créditos, transacciones)
--   3. Vista analítica de perfil de riesgo
--   4. Rol de SOLO LECTURA para el agente Text-to-SQL
--   5. Datos sintéticos realistas (CLP)
-- =====================================================================

CREATE EXTENSION IF NOT EXISTS vector;

-- ---------------------------------------------------------------------
-- 1. RAG: fragmentos de documentos vectorizados
-- ---------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS document_chunks (
    id           BIGSERIAL PRIMARY KEY,
    source       TEXT        NOT NULL,
    chunk_index  INT         NOT NULL,
    section      TEXT,
    content      TEXT        NOT NULL,
    metadata     JSONB       NOT NULL DEFAULT '{}'::jsonb,
    embedding    vector(1536) NOT NULL,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT uq_document_chunk UNIQUE (source, chunk_index)
);

CREATE INDEX IF NOT EXISTS idx_document_chunks_embedding
    ON document_chunks USING hnsw (embedding vector_cosine_ops);

CREATE INDEX IF NOT EXISTS idx_document_chunks_source
    ON document_chunks (source);

-- ---------------------------------------------------------------------
-- 2. Modelo relacional bancario
-- ---------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS clientes (
    cliente_id                SERIAL PRIMARY KEY,
    rut                       VARCHAR(12)   NOT NULL UNIQUE,
    nombre                    VARCHAR(80)   NOT NULL,
    apellido                  VARCHAR(80)   NOT NULL,
    fecha_nacimiento          DATE          NOT NULL,
    email                     VARCHAR(120)  NOT NULL UNIQUE,
    telefono                  VARCHAR(20),
    ciudad                    VARCHAR(60)   NOT NULL,
    ocupacion                 VARCHAR(80)   NOT NULL,
    tipo_contrato             VARCHAR(20)   NOT NULL
        CHECK (tipo_contrato IN ('indefinido', 'plazo_fijo', 'independiente', 'pensionado')),
    antiguedad_laboral_meses  INT           NOT NULL CHECK (antiguedad_laboral_meses >= 0),
    ingreso_mensual           NUMERIC(14,2) NOT NULL CHECK (ingreso_mensual >= 0),
    score_crediticio          INT           NOT NULL CHECK (score_crediticio BETWEEN 1 AND 999),
    en_dicom                  BOOLEAN       NOT NULL DEFAULT FALSE,
    es_pep                    BOOLEAN       NOT NULL DEFAULT FALSE,
    segmento                  VARCHAR(20)   NOT NULL
        CHECK (segmento IN ('masivo', 'preferente', 'premium')),
    fecha_alta                DATE          NOT NULL
);

COMMENT ON COLUMN clientes.ingreso_mensual  IS 'Renta líquida mensual acreditada en CLP';
COMMENT ON COLUMN clientes.score_crediticio IS 'Score interno FinCore, escala 1-999';
COMMENT ON COLUMN clientes.en_dicom         IS 'Registra morosidad en boletín comercial (DICOM)';
COMMENT ON COLUMN clientes.es_pep           IS 'Persona Expuesta Políticamente';

CREATE TABLE IF NOT EXISTS cuentas (
    cuenta_id       SERIAL PRIMARY KEY,
    cliente_id      INT           NOT NULL REFERENCES clientes(cliente_id) ON DELETE RESTRICT,
    numero_cuenta   VARCHAR(20)   NOT NULL UNIQUE,
    tipo_cuenta     VARCHAR(20)   NOT NULL
        CHECK (tipo_cuenta IN ('corriente', 'vista', 'ahorro', 'tarjeta_credito')),
    moneda          CHAR(3)       NOT NULL DEFAULT 'CLP',
    saldo           NUMERIC(14,2) NOT NULL DEFAULT 0,
    cupo_aprobado   NUMERIC(14,2) NOT NULL DEFAULT 0,
    estado          VARCHAR(12)   NOT NULL DEFAULT 'activa'
        CHECK (estado IN ('activa', 'bloqueada', 'cerrada')),
    fecha_apertura  DATE          NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_cuentas_cliente ON cuentas (cliente_id);

CREATE TABLE IF NOT EXISTS creditos (
    credito_id          SERIAL PRIMARY KEY,
    cliente_id          INT           NOT NULL REFERENCES clientes(cliente_id) ON DELETE RESTRICT,
    tipo_credito        VARCHAR(20)   NOT NULL
        CHECK (tipo_credito IN ('consumo', 'hipotecario', 'automotriz')),
    monto_original      NUMERIC(14,2) NOT NULL CHECK (monto_original > 0),
    saldo_pendiente     NUMERIC(14,2) NOT NULL CHECK (saldo_pendiente >= 0),
    tasa_anual          NUMERIC(5,2)  NOT NULL,
    plazo_meses         INT           NOT NULL CHECK (plazo_meses > 0),
    cuota_mensual       NUMERIC(14,2) NOT NULL CHECK (cuota_mensual >= 0),
    fecha_otorgamiento  DATE          NOT NULL,
    dias_mora           INT           NOT NULL DEFAULT 0 CHECK (dias_mora >= 0),
    estado              VARCHAR(12)   NOT NULL DEFAULT 'vigente'
        CHECK (estado IN ('vigente', 'pagado', 'castigado'))
);

CREATE INDEX IF NOT EXISTS idx_creditos_cliente ON creditos (cliente_id);

CREATE TABLE IF NOT EXISTS transacciones (
    transaccion_id  BIGSERIAL PRIMARY KEY,
    cuenta_id       INT           NOT NULL REFERENCES cuentas(cuenta_id) ON DELETE RESTRICT,
    fecha           TIMESTAMP     NOT NULL,
    tipo            VARCHAR(10)   NOT NULL CHECK (tipo IN ('abono', 'cargo')),
    categoria       VARCHAR(40)   NOT NULL,
    canal           VARCHAR(20)   NOT NULL
        CHECK (canal IN ('transferencia', 'tarjeta', 'efectivo', 'pac', 'sucursal')),
    monto           NUMERIC(14,2) NOT NULL CHECK (monto > 0),
    descripcion     VARCHAR(200)  NOT NULL,
    comercio        VARCHAR(100)
);

CREATE INDEX IF NOT EXISTS idx_transacciones_cuenta_fecha ON transacciones (cuenta_id, fecha DESC);
CREATE INDEX IF NOT EXISTS idx_transacciones_categoria    ON transacciones (categoria);

-- ---------------------------------------------------------------------
-- 3. Vista analítica de riesgo (facilita los casos híbridos SQL + RAG)
-- ---------------------------------------------------------------------
CREATE OR REPLACE VIEW v_perfil_riesgo_cliente AS
SELECT
    cl.cliente_id,
    cl.rut,
    cl.nombre || ' ' || cl.apellido                                   AS nombre_completo,
    EXTRACT(YEAR FROM age(CURRENT_DATE, cl.fecha_nacimiento))::INT    AS edad,
    cl.ocupacion,
    cl.tipo_contrato,
    cl.antiguedad_laboral_meses,
    cl.ingreso_mensual,
    cl.score_crediticio,
    CASE
        WHEN cl.score_crediticio >= 800 THEN 'A'
        WHEN cl.score_crediticio >= 700 THEN 'B'
        WHEN cl.score_crediticio >= 600 THEN 'C'
        WHEN cl.score_crediticio >= 450 THEN 'D'
        ELSE 'E'
    END                                                               AS categoria_riesgo,
    cl.en_dicom,
    cl.es_pep,
    cl.segmento,
    COALESCE(cr.creditos_vigentes, 0)                                 AS creditos_vigentes,
    COALESCE(cr.creditos_castigados, 0)                               AS creditos_castigados,
    COALESCE(cr.total_cuotas_mensuales, 0)                            AS total_cuotas_mensuales,
    ROUND(COALESCE(cr.total_cuotas_mensuales, 0)
          / NULLIF(cl.ingreso_mensual, 0) * 100, 2)                   AS carga_financiera_pct,
    COALESCE(cr.deuda_total_vigente, 0)                               AS deuda_total_vigente,
    COALESCE(cr.max_dias_mora, 0)                                     AS max_dias_mora
FROM clientes cl
LEFT JOIN (
    SELECT
        cliente_id,
        COUNT(*) FILTER (WHERE estado = 'vigente')                         AS creditos_vigentes,
        COUNT(*) FILTER (WHERE estado = 'castigado')                       AS creditos_castigados,
        SUM(cuota_mensual) FILTER (WHERE estado = 'vigente')               AS total_cuotas_mensuales,
        SUM(saldo_pendiente) FILTER (WHERE estado IN ('vigente','castigado')) AS deuda_total_vigente,
        MAX(dias_mora) FILTER (WHERE estado IN ('vigente','castigado'))    AS max_dias_mora
    FROM creditos
    GROUP BY cliente_id
) cr ON cr.cliente_id = cl.cliente_id;

-- ---------------------------------------------------------------------
-- 4. Rol de SOLO LECTURA para Text-to-SQL (defensa en profundidad)
--    La contraseña debe coincidir con READONLY_PASSWORD del .env
-- ---------------------------------------------------------------------
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'fincore_reader') THEN
        CREATE ROLE fincore_reader LOGIN PASSWORD 'fincore_reader_pass';
    END IF;
END
$$;

REVOKE ALL ON ALL TABLES IN SCHEMA public FROM fincore_reader;
REVOKE CREATE ON SCHEMA public FROM PUBLIC;
GRANT USAGE ON SCHEMA public TO fincore_reader;
GRANT SELECT ON clientes, cuentas, creditos, transacciones, v_perfil_riesgo_cliente TO fincore_reader;
ALTER ROLE fincore_reader SET default_transaction_read_only = on;
ALTER ROLE fincore_reader SET statement_timeout = '5s';

-- ---------------------------------------------------------------------
-- 5. Datos sintéticos
-- ---------------------------------------------------------------------
INSERT INTO clientes
    (rut, nombre, apellido, fecha_nacimiento, email, telefono, ciudad, ocupacion,
     tipo_contrato, antiguedad_laboral_meses, ingreso_mensual, score_crediticio,
     en_dicom, es_pep, segmento, fecha_alta)
VALUES
    ('16.482.391-5', 'Camila',    'Rojas Fuentes',      '1988-04-12', 'camila.rojas@mail.cl',      '+56 9 8123 4501', 'Santiago',     'Ingeniera Civil Industrial', 'indefinido',     48,  2800000, 812, FALSE, FALSE, 'preferente', '2017-03-14'),
    ('19.734.205-2', 'Matías',    'González Soto',      '1997-09-30', 'matias.gonzalez@mail.cl',   '+56 9 7345 1290', 'Valparaíso',   'Vendedor de Retail',         'plazo_fijo',      8,   650000, 590, FALSE, FALSE, 'masivo',     '2021-07-02'),
    ('13.905.118-K', 'Valentina', 'Muñoz Pérez',        '1979-01-22', 'valentina.munoz@mail.cl',   '+56 9 9234 5678', 'Santiago',     'Médica Cirujana',            'independiente',  60,  4500000, 845, FALSE, FALSE, 'premium',    '2012-11-20'),
    ('18.221.674-8', 'Benjamín',  'Díaz Contreras',     '1993-06-05', 'benjamin.diaz@mail.cl',     '+56 9 6678 2234', 'Concepción',   'Analista de Datos',          'indefinido',     14,  1350000, 705, FALSE, FALSE, 'masivo',     '2019-02-11'),
    ('12.556.903-1', 'Sofía',     'Herrera Silva',      '1975-11-17', 'sofia.herrera@mail.cl',     '+56 9 5512 9087', 'Temuco',       'Profesora de Enseñanza Media','indefinido',   120,  1150000, 760, FALSE, FALSE, 'masivo',     '2009-08-03'),
    ('17.390.442-6', 'Joaquín',   'Martínez Vargas',    '1990-03-08', 'joaquin.martinez@mail.cl',  '+56 9 8890 3341', 'Santiago',     'Diseñador UX Freelance',     'independiente',  18,  1900000, 680, FALSE, FALSE, 'preferente', '2020-05-19'),
    ('6.781.230-4',  'Isidora',   'Castro Morales',     '1954-02-26', 'isidora.castro@mail.cl',    '+56 9 4421 7765', 'Viña del Mar', 'Pensionada',                 'pensionado',    240,   900000, 730, FALSE, FALSE, 'masivo',     '2001-01-15'),
    ('15.118.567-3', 'Tomás',     'Reyes Núñez',        '1984-08-14', 'tomas.reyes@mail.cl',       '+56 9 3378 6612', 'Antofagasta',  'Operario de Bodega',         'plazo_fijo',     11,   780000, 410, TRUE,  FALSE, 'masivo',     '2015-10-07'),
    ('10.443.872-9', 'Antonia',   'López Espinoza',     '1969-12-01', 'antonia.lopez@mail.cl',     '+56 9 9911 2200', 'Santiago',     'Gerente General',            'indefinido',     96,  6200000, 880, FALSE, TRUE,  'premium',    '2005-06-28'),
    ('20.567.331-7', 'Lucas',     'Torres Gutiérrez',   '2003-07-19', 'lucas.torres@mail.cl',      '+56 9 2245 8890', 'La Serena',    'Desarrollador Junior',       'plazo_fijo',     13,   720000, 640, FALSE, FALSE, 'masivo',     '2024-01-09'),
    ('16.009.214-0', 'Fernanda',  'Araya Campos',       '1986-05-27', 'fernanda.araya@mail.cl',    '+56 9 7712 4433', 'Rancagua',     'Contadora Auditora',         'indefinido',     36,  2100000, 790, FALSE, FALSE, 'preferente', '2014-09-16'),
    ('17.865.402-K', 'Diego',     'Sepúlveda Ramírez',  '1991-10-03', 'diego.sepulveda@mail.cl',   '+56 9 6634 1178', 'Iquique',      'Comerciante',                'indefinido',      9,  1600000, 655, FALSE, FALSE, 'masivo',     '2023-03-22');

INSERT INTO cuentas (cliente_id, numero_cuenta, tipo_cuenta, saldo, cupo_aprobado, estado, fecha_apertura) VALUES
    ( 1, '00-101-48211-01', 'corriente',        3850000,        0, 'activa',    '2017-03-14'),
    ( 1, '00-101-48211-02', 'ahorro',          12400000,        0, 'activa',    '2018-01-10'),
    ( 1, '00-101-48211-03', 'tarjeta_credito',   640000,  2500000, 'activa',    '2017-03-14'),
    ( 2, '00-102-77310-01', 'vista',              84000,        0, 'activa',    '2021-07-02'),
    ( 2, '00-102-77310-02', 'tarjeta_credito',   392000,   400000, 'bloqueada', '2022-02-15'),
    ( 3, '00-103-12098-01', 'corriente',        9200000,        0, 'activa',    '2012-11-20'),
    ( 3, '00-103-12098-02', 'ahorro',          48000000,        0, 'activa',    '2013-04-02'),
    ( 3, '00-103-12098-03', 'tarjeta_credito',  1850000,  6000000, 'activa',    '2012-11-20'),
    ( 4, '00-104-56221-01', 'corriente',         410000,        0, 'activa',    '2019-02-11'),
    ( 4, '00-104-56221-02', 'tarjeta_credito',  1320000,  1500000, 'activa',    '2019-02-11'),
    ( 5, '00-105-90331-01', 'corriente',        1280000,        0, 'activa',    '2009-08-03'),
    ( 5, '00-105-90331-02', 'ahorro',           6900000,        0, 'activa',    '2010-12-01'),
    ( 6, '00-106-33417-01', 'corriente',        2150000,        0, 'activa',    '2020-05-19'),
    ( 6, '00-106-33417-02', 'tarjeta_credito',   870000,  2000000, 'activa',    '2020-05-19'),
    ( 7, '00-107-12450-01', 'vista',             520000,        0, 'activa',    '2001-01-15'),
    ( 7, '00-107-12450-02', 'ahorro',          21500000,        0, 'activa',    '2003-06-30'),
    ( 8, '00-108-66721-01', 'vista',              12000,        0, 'activa',    '2015-10-07'),
    ( 9, '00-109-44870-01', 'corriente',       15800000,        0, 'activa',    '2005-06-28'),
    ( 9, '00-109-44870-02', 'ahorro',         135000000,        0, 'activa',    '2006-02-14'),
    ( 9, '00-109-44870-03', 'tarjeta_credito',  2400000, 10000000, 'activa',    '2005-06-28'),
    (10, '00-110-23319-01', 'vista',             190000,        0, 'activa',    '2024-01-09'),
    (11, '00-111-87602-01', 'corriente',        2640000,        0, 'activa',    '2014-09-16'),
    (11, '00-111-87602-02', 'tarjeta_credito',   410000,  2200000, 'activa',    '2014-09-16'),
    (12, '00-112-50943-01', 'corriente',       31700000,        0, 'activa',    '2023-03-22');

INSERT INTO creditos
    (cliente_id, tipo_credito, monto_original, saldo_pendiente, tasa_anual, plazo_meses,
     cuota_mensual, fecha_otorgamiento, dias_mora, estado)
VALUES
    ( 1, 'consumo',       6000000,   3200000, 14.40,  24,  290000, '2025-09-01',   0, 'vigente'),
    ( 2, 'consumo',       2500000,   1900000, 26.90,  24,  125000, '2025-06-15',  45, 'vigente'),
    ( 3, 'hipotecario', 120000000,  98000000,  4.35, 240,  980000, '2019-04-10',   0, 'vigente'),
    ( 3, 'automotriz',   15000000,   9000000,  9.80,  48,  420000, '2024-08-20',   0, 'vigente'),
    ( 4, 'consumo',       8000000,   6900000, 18.50,  36,  395000, '2025-10-05',   0, 'vigente'),
    ( 4, 'automotriz',    9000000,   7000000, 11.20,  60,  210000, '2025-03-12',   0, 'vigente'),
    ( 5, 'consumo',       3000000,         0, 15.90,  36,       0, '2020-02-01',   0, 'pagado'),
    ( 6, 'consumo',       4000000,   2600000, 16.70,  36,  160000, '2025-01-20',   0, 'vigente'),
    ( 8, 'consumo',       3500000,   2300000, 29.90,  36,       0, '2022-05-30', 210, 'castigado'),
    ( 8, 'consumo',       1500000,   1250000, 31.50,  24,   98000, '2025-08-11',  95, 'vigente'),
    ( 9, 'hipotecario', 280000000, 190000000,  4.10, 300, 1650000, '2016-11-03',   0, 'vigente'),
    (11, 'automotriz',   11000000,   6200000, 10.40,  48,  260000, '2024-04-18',   0, 'vigente'),
    (12, 'consumo',       5000000,   4300000, 17.80,  36,  180000, '2026-04-07',   0, 'vigente');

-- Semilla fija => datos reproducibles en cada inicialización
SELECT setseed(0.42);

-- 5.1 Remuneraciones / honorarios / pensión (6 meses, cuenta principal)
INSERT INTO transacciones (cuenta_id, fecha, tipo, categoria, canal, monto, descripcion, comercio)
SELECT
    cu.cuenta_id,
    date_trunc('month', CURRENT_DATE) - make_interval(months => m) + INTERVAL '27 days 09:15',
    'abono',
    CASE cl.tipo_contrato
        WHEN 'independiente' THEN 'honorarios'
        WHEN 'pensionado'    THEN 'pension'
        ELSE 'remuneracion'
    END,
    'transferencia',
    cl.ingreso_mensual,
    CASE cl.tipo_contrato
        WHEN 'independiente' THEN 'Pago de honorarios por servicios profesionales'
        WHEN 'pensionado'    THEN 'Pago de pensión AFP'
        ELSE 'Pago de remuneraciones'
    END,
    CASE cl.tipo_contrato
        WHEN 'independiente' THEN 'Clientes varios'
        WHEN 'pensionado'    THEN 'AFP Modelo'
        ELSE 'Empleador'
    END
FROM cuentas cu
JOIN clientes cl ON cl.cliente_id = cu.cliente_id
CROSS JOIN generate_series(1, 6) AS m
WHERE cu.tipo_cuenta IN ('corriente', 'vista');

-- 5.2 Compras y gastos cotidianos (45 por cliente en los últimos 180 días)
INSERT INTO transacciones (cuenta_id, fecha, tipo, categoria, canal, monto, descripcion, comercio)
SELECT
    g.cuenta_id,
    CURRENT_DATE - (floor(random() * 180))::INT + make_interval(mins => (floor(random() * 900) + 420)::INT),
    'cargo',
    (ARRAY['supermercado','combustible','restaurantes','salud','educacion','servicios_basicos','entretenimiento','transporte','retail','farmacia'])[g.idx],
    CASE WHEN g.idx IN (5, 6) THEN 'pac' ELSE 'tarjeta' END,
    ROUND((g.ingreso_mensual * (0.004 + random() * 0.035))::NUMERIC, 0),
    (ARRAY['Compra supermercado','Carga de combustible','Consumo restaurante','Atención médica','Pago colegiatura/arancel','Pago cuenta servicios básicos','Suscripción streaming / cine','Pago transporte / app movilidad','Compra tienda por departamento','Compra farmacia'])[g.idx],
    (ARRAY['Lider','Copec','Restaurante El Puerto','Clínica Central','Universidad Andina','Enel / Aguas Andinas','Cinemark','Uber','Falabella','Cruz Verde'])[g.idx]
FROM (
    SELECT cu.cuenta_id, cl.ingreso_mensual, (floor(random() * 10) + 1)::INT AS idx
    FROM cuentas cu
    JOIN clientes cl ON cl.cliente_id = cu.cliente_id
    CROSS JOIN generate_series(1, 45)
    WHERE cu.tipo_cuenta IN ('corriente', 'vista')
) g;

-- 5.3 Pago de cuotas de créditos vigentes al día (6 meses)
INSERT INTO transacciones (cuenta_id, fecha, tipo, categoria, canal, monto, descripcion, comercio)
SELECT
    cu.cuenta_id,
    date_trunc('month', CURRENT_DATE) - make_interval(months => m) + INTERVAL '4 days 08:00',
    'cargo',
    'pago_credito',
    'pac',
    cr.cuota_mensual,
    'Pago cuota crédito ' || cr.tipo_credito || ' N° ' || cr.credito_id,
    'FinCore Bank'
FROM creditos cr
JOIN cuentas cu ON cu.cliente_id = cr.cliente_id AND cu.tipo_cuenta IN ('corriente', 'vista')
CROSS JOIN generate_series(1, 6) AS m
WHERE cr.estado = 'vigente' AND cr.dias_mora = 0 AND cr.cuota_mensual > 0;

-- 5.4 Patrones atípicos para escenarios de compliance (AML / UAF)
--     Diego Sepúlveda: depósitos en efectivo fraccionados bajo el umbral de reporte.
INSERT INTO transacciones (cuenta_id, fecha, tipo, categoria, canal, monto, descripcion, comercio)
SELECT cu.cuenta_id, CURRENT_DATE - d + TIME '11:30', 'abono', 'deposito_efectivo', 'efectivo', monto, 'Depósito en efectivo en caja', 'Sucursal Iquique Centro'
FROM cuentas cu
CROSS JOIN (VALUES (12, 9400000), (19, 9650000), (26, 9800000), (33, 9550000)) AS v(d, monto)
WHERE cu.numero_cuenta = '00-112-50943-01';

--     Antonia López (PEP): transferencias internacionales de alto monto.
INSERT INTO transacciones (cuenta_id, fecha, tipo, categoria, canal, monto, descripcion, comercio)
SELECT cu.cuenta_id, CURRENT_DATE - d + TIME '15:45', 'cargo', 'transferencia_internacional', 'transferencia', monto, 'Transferencia internacional SWIFT', destino
FROM cuentas cu
CROSS JOIN (VALUES (8, 42000000, 'Beneficiario en Panamá'), (40, 38500000, 'Beneficiario en Islas Caimán')) AS v(d, monto, destino)
WHERE cu.numero_cuenta = '00-109-44870-01';

--     Matías González: avances en efectivo con tarjeta (estrés de liquidez).
INSERT INTO transacciones (cuenta_id, fecha, tipo, categoria, canal, monto, descripcion, comercio)
SELECT cu.cuenta_id, CURRENT_DATE - d + TIME '22:10', 'cargo', 'avance_efectivo', 'efectivo', monto, 'Avance en efectivo tarjeta de crédito', 'Cajero automático'
FROM cuentas cu
CROSS JOIN (VALUES (15, 120000), (37, 95000), (64, 110000)) AS v(d, monto)
WHERE cu.numero_cuenta = '00-102-77310-02';

ANALYZE;
