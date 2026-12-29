"""The hot path: turn a query into chunks.

Measured on a real KB (6,405 rows / 61 tenants, Railway-internal):

    vector only    1.63 ms wall / 0.16 ms server-side
    hybrid + RRF   1.88 ms wall / 0.44 ms server-side

Of that 1.88ms, ~1.5ms is network and 0.44ms is Postgres. The query plan confirms an
Index Scan on the tenant key returning ~105 rows in 0.024ms, fully cached.

On hybrid weighting — read this before changing the default. Plain RRF weights both
rankings EQUALLY, and on a corpus where BM25 is much weaker than dense that drags the
good ranking down toward the bad one. Measured on BEIR FiQA with human relevance
judgments, equal-weight fusion cost 11-18% nDCG@10:

    bge-small  dense 0.5934 -> equal-weight hybrid 0.5267
    gte-base   dense 0.6303 -> equal-weight hybrid 0.5178

So hybrid_weight is a per-index config value, not a constant. The right value depends on
the corpus: a KB full of SKUs, prices and error codes should weight keywords higher than
a corpus of discursive prose. Set it to 0 to disable the keyword half entirely.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass

import numpy as np

from ..db import conn
from ..models import vector_table_name



# One place for retrieval defaults.
#
# These lived as literals at each call site and had DRIFTED: /v1/retrieve fell back to
# k=4 while /answer fell back to k=3, so the same knowledge base answered differently
# depending on which endpoint you asked. That only shows up on an index whose config
# omits k, which is exactly the case nobody tests.
DEFAULT_K = 3
MAX_K = 50
# New indexes store this weight too (schemas.IndexConfig), so an index saved without one
# behaves like the documented default.
DEFAULT_HYBRID_WEIGHT = 0.25
DEFAULT_CANDIDATES = 30


def clamp_k(requested, configured=None):
    """Resolve k from request -> index config -> default, and bound it.

    Bounded because k is caller-supplied and every extra chunk is memory here and prompt
    tokens downstream; an unbounded k is a trivial way to make the service do unbounded
    work. `is None` rather than `or` so an explicit 0 is rejected as invalid input
    instead of silently meaning "use the default".
    """
    v = requested if requested is not None else (
        configured if configured is not None else DEFAULT_K)
    try:
        v = int(v)
    except (TypeError, ValueError):
        v = DEFAULT_K
    return max(1, min(v, MAX_K))


def mmr_select(cand_ids: list[int], cand_vecs: np.ndarray, qvec: np.ndarray,
               k: int, lam: float) -> list[int]:
    """Maximal Marginal Relevance: pick k results that are relevant to the query AND
    unlike each other.

    Why this exists. Measured head-to-head against the incumbent on 171 questions, nearly
    every loss was a MULTI-FACT question needing content from DIFFERENT sections — "how
    much longer is initial charging than full charge" (two figures, two sections),
    "separate the humidity limit, charging status, optimal range and battery band" (four
    facts). Plain top-k returns the best match plus near-duplicates of it, so all four
    slots describe one region and the second fact is never retrieved. Raising k does not
    help: it returns more of the same region.

    score(d) = lam * sim(d, query) - (1 - lam) * max sim(d, already_selected)

    lam=1.0 is plain relevance (MMR off). Lower values trade relevance for coverage.
    """
    if k >= len(cand_ids) or lam >= 1.0:
        return cand_ids[:k]
    rel = cand_vecs @ qvec                      # vectors are normalised, so this is cosine
    selected: list[int] = []
    remaining = list(range(len(cand_ids)))
    while len(selected) < k and remaining:
        if not selected:
            best = max(remaining, key=lambda i: rel[i])
        else:
            sim_to_sel = cand_vecs[remaining] @ cand_vecs[selected].T   # (r, s)
            redundancy = sim_to_sel.max(axis=1)
            scores = lam * rel[remaining] - (1.0 - lam) * redundancy
            best = remaining[int(np.argmax(scores))]
        selected.append(best)
        remaining.remove(best)
    return [cand_ids[i] for i in selected]


@dataclass
class Hit:
    chunk_id: int
    document_id: str
    content: str
    heading: str | None
    score: float
    vector_rank: int | None
    keyword_rank: int | None
    meta: dict
    # Dense cosine similarity of the matched chunk (the child, even when the parent's
    # text is returned). `score` is RRF and depends only on rank, so the top hit scores
    # the same for a perfect match and for noise; this is the field to threshold on.
    # None for keyword-only hits, which never entered the dense candidate set.
    similarity: float | None = None


def _parse_vec(raw) -> list[float]:
    if isinstance(raw, (list, tuple, np.ndarray)):
        return list(raw)
    return [float(x) for x in str(raw).strip("[]").split(",")]


def _vec_literal(v: np.ndarray) -> str:
    return "[" + ",".join(f"{x:.6f}" for x in v) + "]"


# Stopwords are dropped so they do not dilute the OR query.
_STOP = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "am", "do", "does", "did",
    "what", "which", "who", "whom", "when", "where", "why", "how", "i", "you", "he", "she",
    "it", "we", "they", "my", "your", "of", "to", "in", "on", "for", "with", "at", "by",
    "from", "as", "and", "or", "if", "then", "than", "that", "this", "these", "those",
    "can", "could", "should", "would", "will", "shall", "may", "might", "please", "me",
}


def keyword_query(text: str) -> str:
    """Build an OR-semantics query string for websearch_to_tsquery.

    CRITICAL: plainto_tsquery and websearch_to_tsquery both use AND semantics — EVERY term
    must appear in the same chunk. A natural caller question has 7+ terms, so the keyword
    half matches NOTHING and hybrid search silently does nothing at all. Measured on a real
    index: 'escalation' matched 8 chunks, 'escalation human' matched 0.

    BM25 — the behaviour we actually want — scores a document containing ANY query term and
    weights rare terms higher. OR semantics is the Postgres equivalent. websearch_to_tsquery
    understands the literal word OR, and sanitises arbitrary input, so this stays injection-safe.
    """
    terms = [t for t in re.findall(r"[A-Za-z0-9][A-Za-z0-9'\-]*", text.lower())
             if t not in _STOP and len(t) > 1]
    return " OR ".join(dict.fromkeys(terms))     # dedupe, preserve order


# Each arm reads only the table and columns it ranks. An earlier version joined chunks and
# vectors into one shared CTE; Postgres wrote that out, vectors and text included, on every
# query, and on a 17,000-chunk index the copy cost several times more than the ranking.
SQL = """
WITH vec AS (
    -- Distance computed once, in the subquery, and reused for rank and similarity.
    SELECT id, 1 - dist AS sim, row_number() OVER (ORDER BY dist, id) AS rank
    FROM (
        SELECT v.chunk_id AS id, v.embedding <=> %(qvec)s::vector AS dist
        FROM {vtable} v {vec_filter_join}
        WHERE v.index_id = %(index_id)s {meta_filter}
        ORDER BY dist
        LIMIT %(cand)s
    ) nearest
),
kw AS (
    SELECT id, row_number() OVER (ORDER BY kw_score DESC, id) AS rank
    FROM (
        -- Joining the vector table keeps out parent chunks, which are stored but not searchable.
        SELECT c.id, ts_rank_cd(c.tsv, q) AS kw_score
        FROM websearch_to_tsquery('english', %(qkw)s) q, chunks c
        JOIN {vtable} v ON v.chunk_id = c.id
        WHERE %(kw_weight)s > 0 AND %(qkw)s <> ''
          AND c.index_id = %(index_id)s AND c.tsv @@ q {meta_filter}
        ORDER BY kw_score DESC, c.id
        LIMIT %(cand)s
    ) matched
),
fused AS (
    SELECT COALESCE(v.id, k.id) AS id,
           COALESCE(1.0 / (%(rrf_k)s + v.rank), 0)
             + %(kw_weight)s * COALESCE(1.0 / (%(rrf_k)s + k.rank), 0) AS score,
           v.rank AS vrank, k.rank AS krank, v.sim AS sim
    FROM vec v FULL OUTER JOIN kw k USING (id)
)
SELECT c.id                                  AS chunk_id,
       c.document_id                         AS document_id,
       COALESCE(p.content, c.content)        AS content,
       COALESCE(p.heading, c.heading)        AS heading,
       f.score, f.vrank, f.krank, f.sim, c.meta
FROM fused f
JOIN chunks c ON c.id = f.id
LEFT JOIN chunks p ON p.id = c.parent_id AND %(expand_parents)s
ORDER BY f.score DESC
LIMIT %(k)s
"""


def _sql(vtable: str, meta_filter: str = "") -> str:
    """The retrieval statement. The dense arm needs `chunks` only to filter on metadata."""
    join = "JOIN chunks c ON c.id = v.chunk_id" if meta_filter else ""
    return SQL.format(vtable=vtable, meta_filter=meta_filter, vec_filter_join=join)


def retrieve(
    *,
    index_id: str,
    embedding_dim: int,
    query_text: str,
    query_vector: np.ndarray,
    k: int = 4,
    hybrid_weight: float = DEFAULT_HYBRID_WEIGHT,
    candidates: int = 30,
    rrf_k: int = 60,
    expand_parents: bool = True,
    metadata_filter: dict | None = None,
    mmr_lambda: float = 1.0,
) -> tuple[list[Hit], float]:
    """Returns (hits, elapsed_ms). One SQL statement: tenant filter, dense ranking,
    keyword ranking, weighted RRF fusion, parent expansion.

    mmr_lambda < 1.0 adds a diversity pass: over-fetch, then pick k results that cover
    DIFFERENT regions rather than crowding the best-matching one. Costs one extra round
    trip only in that it fetches candidate vectors; the selection itself is a small
    matrix op (microseconds at these sizes).
    """
    vtable = vector_table_name(embedding_dim)

    params: dict = {
        "index_id": index_id,
        "qvec": _vec_literal(query_vector),
        "qtext": query_text,
        "qkw": keyword_query(query_text),
        "k": k,
        "cand": candidates,
        "kw_weight": float(hybrid_weight),
        "rrf_k": rrf_k,
        "expand_parents": expand_parents,
    }

    meta_filter = ""
    if metadata_filter:
        clauses = []
        for i, (key, value) in enumerate(metadata_filter.items()):
            pk, pv = f"mk{i}", f"mv{i}"
            clauses.append(f"AND c.meta ->> %({pk})s = %({pv})s")
            params[pk], params[pv] = key, str(value)
        meta_filter = " ".join(clauses)

    sql = _sql(vtable, meta_filter)

    t0 = time.perf_counter()
    if mmr_lambda < 1.0:
        # Over-fetch fused candidates WITH their vectors, then diversify.
        params_over = {**params, "k": max(k * 6, candidates)}
        sql_over = sql.replace(
            "SELECT c.id                                  AS chunk_id,",
            "SELECT c.id AS chunk_id, v2.embedding AS emb,")
        sql_over = sql_over.replace(
            "JOIN chunks c ON c.id = f.id",
            f"JOIN chunks c ON c.id = f.id JOIN {vtable} v2 ON v2.chunk_id = c.id")
        with conn() as c, c.cursor() as cur:
            cur.execute(sql_over, params_over)
            cand = cur.fetchall()
        if cand:
            ids = [r["chunk_id"] for r in cand]
            vecs = np.asarray([_parse_vec(r["emb"]) for r in cand], dtype=np.float32)
            keep = set(mmr_select(ids, vecs, np.asarray(query_vector, dtype=np.float32),
                                  k, mmr_lambda))
            rows = [r for r in cand if r["chunk_id"] in keep][:k]
        else:
            rows = []
    else:
        with conn() as c, c.cursor() as cur:
            cur.execute(sql, params)
            rows = cur.fetchall()
    elapsed = (time.perf_counter() - t0) * 1000

    return [
        Hit(
            chunk_id=r["chunk_id"],
            document_id=str(r["document_id"]),
            content=r["content"],
            heading=r["heading"],
            score=float(r["score"]),
            vector_rank=r["vrank"],
            keyword_rank=r["krank"],
            meta=r["meta"] or {},
            similarity=None if r["sim"] is None else float(r["sim"]),
        )
        for r in rows
    ], elapsed


def explain(index_id: str, embedding_dim: int, query_text: str,
            query_vector: np.ndarray, **kw) -> list[str]:
    """EXPLAIN ANALYZE the retrieval query. Server-side timings here exclude network, so
    they are valid regardless of where the client sits — which is how we benchmarked a
    Virginia database from an India laptop."""
    vtable = vector_table_name(embedding_dim)
    params = {
        "index_id": index_id, "qvec": _vec_literal(query_vector), "qtext": query_text,
        "qkw": keyword_query(query_text), "k": kw.get("k", 4), "cand": kw.get("candidates", 30),
        "kw_weight": kw.get("hybrid_weight", DEFAULT_HYBRID_WEIGHT), "rrf_k": kw.get("rrf_k", 60),
        "expand_parents": kw.get("expand_parents", True),
    }
    with conn() as c, c.cursor() as cur:
        cur.execute("EXPLAIN (ANALYZE, BUFFERS) " + _sql(vtable),
                    params)
        return [list(r.values())[0] for r in cur.fetchall()]
