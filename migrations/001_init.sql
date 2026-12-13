-- Quarry schema, v1.
-- Run with: python -m quarry.cli migrate

CREATE SCHEMA IF NOT EXISTS quarry;
CREATE EXTENSION IF NOT EXISTS vector;
SET search_path TO quarry, public;

CREATE TABLE IF NOT EXISTS collections (
  id              uuid PRIMARY KEY,
  name            text NOT NULL,
  slug            text NOT NULL,
  tenant_id       text NOT NULL DEFAULT 'default',
  active_index_id uuid,
  meta            jsonb NOT NULL DEFAULT '{}'::jsonb,
  created_at      timestamptz NOT NULL DEFAULT now(),
  updated_at      timestamptz NOT NULL DEFAULT now(),
  UNIQUE (tenant_id, slug)
);

CREATE TABLE IF NOT EXISTS documents (
  id            uuid PRIMARY KEY,
  collection_id uuid NOT NULL REFERENCES collections(id) ON DELETE CASCADE,
  filename      text NOT NULL,
  mime          text NOT NULL DEFAULT 'application/octet-stream',
  byte_size     bigint NOT NULL DEFAULT 0,
  sha256        text NOT NULL,
  storage_uri   text NOT NULL,
  parsed_uri    text,
  parser_name   text,
  parse_status  text NOT NULL DEFAULT 'pending',
  parse_error   text,
  parsed_chars  integer NOT NULL DEFAULT 0,
  meta          jsonb NOT NULL DEFAULT '{}'::jsonb,
  created_at    timestamptz NOT NULL DEFAULT now(),
  parsed_at     timestamptz,
  UNIQUE (collection_id, sha256)
);
CREATE INDEX IF NOT EXISTS ix_documents_collection ON documents (collection_id);

CREATE TABLE IF NOT EXISTS indexes (
  id             uuid PRIMARY KEY,
  collection_id  uuid NOT NULL REFERENCES collections(id) ON DELETE CASCADE,
  name           text,
  config         jsonb NOT NULL,
  config_hash    text NOT NULL,
  embedder_name  text NOT NULL,
  embedding_dim  integer NOT NULL CHECK (embedding_dim > 0),
  status         text NOT NULL DEFAULT 'pending',
  error          text,
  chunk_count    integer NOT NULL DEFAULT 0,
  document_count integer NOT NULL DEFAULT 0,
  build_seconds  double precision,
  created_at     timestamptz NOT NULL DEFAULT now(),
  built_at       timestamptz,
  UNIQUE (collection_id, config_hash)
);
CREATE INDEX IF NOT EXISTS ix_indexes_collection ON indexes (collection_id);

ALTER TABLE collections
  DROP CONSTRAINT IF EXISTS fk_collections_active_index;
ALTER TABLE collections
  ADD CONSTRAINT fk_collections_active_index
  FOREIGN KEY (active_index_id) REFERENCES indexes(id) ON DELETE SET NULL;

CREATE TABLE IF NOT EXISTS chunks (
  id          bigserial PRIMARY KEY,
  index_id    uuid NOT NULL REFERENCES indexes(id) ON DELETE CASCADE,
  document_id uuid NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
  parent_id   bigint REFERENCES chunks(id) ON DELETE SET NULL,
  ordinal     integer NOT NULL DEFAULT 0,
  heading     text,
  content     text NOT NULL,
  context     text,
  token_count integer NOT NULL DEFAULT 0,
  meta        jsonb NOT NULL DEFAULT '{}'::jsonb,
  tsv         tsvector GENERATED ALWAYS AS
                (to_tsvector('english', coalesce(context,'') || ' ' || content)) STORED
);
CREATE INDEX IF NOT EXISTS ix_chunks_index    ON chunks (index_id);
CREATE INDEX IF NOT EXISTS ix_chunks_document ON chunks (document_id);
CREATE INDEX IF NOT EXISTS ix_chunks_parent   ON chunks (parent_id);
CREATE INDEX IF NOT EXISTS ix_chunks_tsv      ON chunks USING gin (tsv);

-- Vectors live in DIMENSION-SPECIFIC tables: a pgvector column is fixed-width, so one
-- table cannot hold 384-, 768-, 1024- and 1536-dim embeddings. Each index records its
-- embedding_dim, so a query knows which table to read.
--
-- Deliberately NO ivfflat/hnsw index. Every query filters by index_id first, leaving a
-- few hundred rows, and an exact scan over those is faster than ANN while avoiding the
-- degradation a selective WHERE causes on an HNSW index. Revisit above ~100k chunks in
-- a single index, and partition by index_id rather than indexing globally.
CREATE TABLE IF NOT EXISTS chunk_vectors_384 (
  chunk_id  bigint PRIMARY KEY REFERENCES chunks(id) ON DELETE CASCADE,
  index_id  uuid   NOT NULL REFERENCES indexes(id) ON DELETE CASCADE,
  embedding vector(384) NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_cv384_index ON chunk_vectors_384 (index_id);

CREATE TABLE IF NOT EXISTS chunk_vectors_768 (
  chunk_id  bigint PRIMARY KEY REFERENCES chunks(id) ON DELETE CASCADE,
  index_id  uuid   NOT NULL REFERENCES indexes(id) ON DELETE CASCADE,
  embedding vector(768) NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_cv768_index ON chunk_vectors_768 (index_id);

CREATE TABLE IF NOT EXISTS chunk_vectors_1024 (
  chunk_id  bigint PRIMARY KEY REFERENCES chunks(id) ON DELETE CASCADE,
  index_id  uuid   NOT NULL REFERENCES indexes(id) ON DELETE CASCADE,
  embedding vector(1024) NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_cv1024_index ON chunk_vectors_1024 (index_id);

CREATE TABLE IF NOT EXISTS chunk_vectors_1536 (
  chunk_id  bigint PRIMARY KEY REFERENCES chunks(id) ON DELETE CASCADE,
  index_id  uuid   NOT NULL REFERENCES indexes(id) ON DELETE CASCADE,
  embedding vector(1536) NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_cv1536_index ON chunk_vectors_1536 (index_id);

-- Job records. Redis carries the QUEUE; this table is the durable audit trail and the
-- thing clients poll, so a Redis flush loses scheduling but never history.
CREATE TABLE IF NOT EXISTS jobs (
  id            uuid PRIMARY KEY,
  kind          text NOT NULL,
  payload       jsonb NOT NULL,
  status        text NOT NULL DEFAULT 'queued',
  attempts      integer NOT NULL DEFAULT 0,
  error         text,
  collection_id uuid,
  created_at    timestamptz NOT NULL DEFAULT now(),
  started_at    timestamptz,
  finished_at   timestamptz
);
CREATE INDEX IF NOT EXISTS ix_jobs_status     ON jobs (status);
CREATE INDEX IF NOT EXISTS ix_jobs_collection ON jobs (collection_id);
