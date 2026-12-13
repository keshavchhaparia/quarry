"""Schema constants and helpers.

There is deliberately NO ORM here. `migrations/001_init.sql` is the single source of truth
for schema, and queries go through raw psycopg — the hot retrieval path is one hand-written
SQL statement whose plan we care about, and an ORM would only obscure it.
"""
from __future__ import annotations

from enum import StrEnum


class ParseStatus(StrEnum):
    pending = "pending"
    parsing = "parsing"
    ready = "ready"
    failed = "failed"


class IndexStatus(StrEnum):
    pending = "pending"
    building = "building"
    ready = "ready"
    failed = "failed"


class JobStatus(StrEnum):
    queued = "queued"
    running = "running"
    done = "done"
    failed = "failed"


# Vectors live in dimension-specific tables: a pgvector column is fixed-width, so one
# table cannot hold 384-, 768-, 1024- and 1536-dim embeddings. Each index records its
# embedding_dim, so a query knows which table to read. Adding a model with a new
# dimension means one migration (a new table) — never a redesign.
SUPPORTED_DIMS: tuple[int, ...] = (384, 768, 1024, 1536)


def vector_table_name(dim: int) -> str:
    if dim not in SUPPORTED_DIMS:
        raise ValueError(
            f"unsupported embedding dimension {dim}; add a chunk_vectors_{dim} table in a "
            f"migration and extend SUPPORTED_DIMS. supported: {SUPPORTED_DIMS}")
    return f"chunk_vectors_{dim}"
