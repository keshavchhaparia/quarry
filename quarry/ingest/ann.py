"""An approximate (HNSW) vector index for one large Quarry index, built automatically.

An exact scan compares the question with every vector (each chunk's, and one per table row), so its
cost grows with the index. Below `ann_min_chunks` vectors that is fast and exact, and nothing is built
here. Above it, the index gets its own partial HNSW index holding only its own vectors, so other
indexes in the table never dilute the search.
It stores half-precision vectors: half the size, and the same results in our tests.
`indexes.ann_index` records that it exists, and retrieval/query.py decides when to use it.
"""
from __future__ import annotations

import logging
import uuid

from psycopg import sql

from ..config import settings
from ..db import autocommit
from ..models import vector_table_name

log = logging.getLogger("quarry.ann")


def ann_index_name(index_id: str) -> str:
    return f"ann_{uuid.UUID(str(index_id)).hex}"


def drop_ann_index(index_id: str) -> None:
    with autocommit() as c:
        c.execute("UPDATE indexes SET ann_index = false WHERE id = %s", (index_id,))
        c.execute(sql.SQL("DROP INDEX CONCURRENTLY IF EXISTS {}").format(
            sql.Identifier(ann_index_name(index_id))))


def build_ann_index(index_id: str, dim: int, vectors: int) -> bool:
    """Build it if the index is large enough. A failure is logged, not raised: search stays exact."""
    cfg = settings()
    if vectors < cfg.ann_min_chunks:
        return False
    create = sql.SQL("CREATE INDEX CONCURRENTLY {} ON {} USING hnsw "
                     "((embedding::halfvec({})) halfvec_cosine_ops) WHERE index_id = {}").format(
        sql.Identifier(ann_index_name(index_id)), sql.Identifier(vector_table_name(dim)),
        sql.Literal(dim), sql.Literal(uuid.UUID(str(index_id))))
    # The graph is built in the order rows are stored. Documents arrive one topic at a time, and then
    # topics are poorly linked: some questions get stuck in the wrong one and find nothing. Storing
    # the vectors in random order first links them.
    shuffle = sql.SQL("WITH taken AS (DELETE FROM {table} WHERE index_id = {index} RETURNING *) "
                      "INSERT INTO {table} SELECT * FROM taken ORDER BY hashint8(chunk_id), part").format(
        table=sql.Identifier(vector_table_name(dim)), index=sql.Literal(uuid.UUID(str(index_id))))
    try:
        with autocommit() as c:
            c.execute(shuffle)
            c.execute("SELECT set_config('maintenance_work_mem', %s, false)", (cfg.ann_build_memory,))
            # A parallel build puts that memory in /dev/shm, which is only 64 MB in a default container.
            c.execute("SET max_parallel_maintenance_workers = 0")
            c.execute(create)
            c.execute("UPDATE indexes SET ann_index = true WHERE id = %s", (index_id,))
        return True
    except Exception:                             # noqa: BLE001
        log.exception("no ANN index for %s: search stays exact", index_id)
        drop_ann_index(index_id)                  # a failed concurrent build leaves an invalid index
        return False
