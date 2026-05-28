CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS pages (
    id              SERIAL PRIMARY KEY,
    company         TEXT     NOT NULL,
    fiscal_year     INTEGER  NOT NULL,
    language        TEXT     NOT NULL,
    page_no         INTEGER  NOT NULL,
    page_text       TEXT     NOT NULL,
    embedding       vector(1024) NOT NULL,
    UNIQUE (company, fiscal_year, language, page_no)
);

CREATE INDEX IF NOT EXISTS pages_embedding_hnsw_cos
    ON pages USING hnsw (embedding vector_cosine_ops);
