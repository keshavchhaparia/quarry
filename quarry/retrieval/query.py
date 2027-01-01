"""The hot path: turn a query into chunks.

Measured on a real KB (6,405 rows / 61 tenants, Railway-internal):

    vector only    1.63 ms wall / 0.16 ms server-side
    hybrid        1.88 ms wall / 0.44 ms server-side

Of that 1.88ms, ~1.5ms is network and 0.44ms is Postgres. The query plan confirms an
Index Scan on the tenant key returning ~105 rows in 0.024ms, fully cached.

How the two rankings are combined. Each arm's scores are put on a scale from 0 to 1 and added:

    dense     0 for the weakest of the candidates, 1 for the strongest
    keywords  the chunk's BM25 score as a share of the best score those words could reach

The keyword share is what makes one weight work for different kinds of data: a long, loosely
worded question matches a small share of its words anywhere and stays mostly semantic, while an
error code or a product name that matches in full counts as much as the best dense hit. The
earlier method, Reciprocal Rank Fusion, saw only positions, so a poor keyword match in first
place counted as much as a perfect one. Measurements are in experiments/README.md.

A chunk with a table has a vector per row as well as its own, and its dense score is that of the
nearest one (ingest/table_rows.py).

A third, smaller part goes to candidates in which neighbouring words of the question stand together
("net income"). It is worth half of what the keywords are, and grows and shrinks with them.

`hybrid_weight` sets how much keywords count. At the default, 0.25, a chunk with every keyword at
its best counts as much as the best dense hit. 0 turns keywords off.
"""
from __future__ import annotations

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
# Turns hybrid_weight into the multiplier of the keyword share, so that the default means "equal".
# Indexes store 0.25 from when ranks were fused; this keeps their stored value right.
KEYWORD_SCALE = 1 / DEFAULT_HYBRID_WEIGHT
# How much words standing together, as in the question, count next to the words themselves. "Error
# code" is then worth more than an error here and a code there. Best of 0.25 and 0.5 on public data.
PAIR_SHARE = 0.5
# Pairs count for more in a chunk that is largely numbers. Tables of one kind share their words, and
# what tells them apart is a row's whole name: "deferred tax assets", not "assets". Pairs there count
# 1 + TABLE_BOOST x (share of numbers - TABLE_FROM) times as much; prose stays below TABLE_FROM.
TABLE_BOOST = 12.0
TABLE_FROM = 0.15
# Nearest vectors read for each candidate chunk wanted, since several can be rows of one table. 3 already
# gave every benchmark question the same result as reading them all; 5 leaves room for longer tables.
VECTORS_PER_CHUNK = 5
# Taken off the cosine of a table row. A row is a few words long, and short texts score a little higher
# than whole chunks do, so without this tables crowd out prose. 0.02 kept nearly all that rows gain on
# tables and halved what they cost elsewhere.
ROW_HANDICAP = 0.02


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
    # text is returned). If a table row was the nearest match it is that row's, less ROW_HANDICAP.
    # `score` is relative to the other candidates of the same question, so
    # the top hit scores high even for noise; this is the field to threshold on.
    # None for keyword-only hits, which never entered the dense candidate set.
    similarity: float | None = None
    # Cross-encoder score, set only when reranking was asked for; hits are then in this order.
    rerank_score: float | None = None


def _parse_vec(raw) -> list[float]:
    if isinstance(raw, (list, tuple, np.ndarray)):
        return list(raw)
    return [float(x) for x in str(raw).strip("[]").split(",")]


def _vec_literal(v: np.ndarray) -> str:
    return "[" + ",".join(f"{x:.6f}" for x in v) + "]"


# Each arm reads only the table and columns it ranks. An earlier version joined chunks and
# vectors into one shared CTE; Postgres wrote that out, vectors and text included, on every
# query, and on a 17,000-chunk index the copy cost several times more than the ranking.
SQL = """
WITH vec AS (
    -- Distance computed once, in the subquery, and reused for rank and similarity.
    SELECT id, 1 - dist AS sim, row_number() OVER (ORDER BY dist, id) AS rank
    FROM (
        -- A chunk with a table has a vector per row as well (ingest/table_rows.py). Its nearest counts.
        SELECT id, min(dist + CASE WHEN part > 0 THEN %(row_handicap)s ELSE 0 END) AS dist
        FROM (
            SELECT v.chunk_id AS id, v.part, {distance} AS dist
            FROM {vtable} v {vec_filter_join}
            WHERE v.index_id = %(index_id)s {meta_filter}
            ORDER BY dist
            LIMIT %(cand)s * %(vectors_per_chunk)s
        ) vectors
        GROUP BY id
        ORDER BY dist, id
        LIMIT %(cand)s
    ) nearest
),
words AS (
    -- The question's words. Scores are stored best first, so the first is the most a word can add.
    SELECT chunk_ids, scores, scores[1] AS best
    FROM keyword_postings
    WHERE %(kw_weight)s > 0 AND index_id = %(index_id)s
      AND term = ANY(tsvector_to_array(keyword_terms(%(qtext)s)))
),
kw AS (
    -- BM25: every word's score per chunk is precomputed (migrations/004), so this only adds up.
    SELECT id, kw_score / (SELECT sum(best) FROM words) AS share,
           row_number() OVER (ORDER BY kw_score DESC, id) AS rank
    FROM (
        SELECT p.id, sum(p.score) AS kw_score
        FROM words w
        CROSS JOIN LATERAL unnest(w.chunk_ids, w.scores) AS p(id, score) {kw_filter_join}
        WHERE true {meta_filter}
        GROUP BY p.id
        ORDER BY kw_score DESC, p.id
        LIMIT %(cand)s
    ) matched
),
fused AS (
    SELECT COALESCE(v.id, k.id) AS id,
           COALESCE(v.scaled, 0) + %(kw_weight)s * COALESCE(k.share, 0) AS score,
           v.rank AS vrank, k.rank AS krank, v.sim AS sim
    FROM (
        SELECT *, COALESCE((sim - min(sim) OVER ()) / NULLIF(max(sim) OVER () - min(sim) OVER (), 0), 1) AS scaled
        FROM vec
    ) v FULL OUTER JOIN kw k USING (id)
),
asked AS (
    -- The question's neighbouring words, stop words aside ("reset the terminal": reset, terminal),
    -- each pair worth more the rarer its words are.
    SELECT DISTINCT ON (word, next) rarity + next_rarity AS weight,
           tsquery_phrase(word_query, next_query, 1)
             || tsquery_phrase(word_query, next_query, 2)       -- a word in between
             || tsquery_phrase(word_query, next_query, 3) AS phrase
    FROM (
        SELECT word, rarity, lead(word) OVER w AS next, lead(rarity) OVER w AS next_rarity,
               word_query, lead(word_query) OVER w AS next_query
        FROM (
            SELECT q.lexeme AS word, unnest(q.positions) AS position,
                   -- quoted by hand: a backslash makes quote_literal add an E, which tsquery rejects
                   ('''' || replace(replace(q.lexeme, '\\', '\\\\'), '''', '''''') || '''')::tsquery AS word_query,
                   ln(1 + (i.chunk_count + 0.5) / (COALESCE(cardinality(p.chunk_ids), 0) + 0.5)) AS rarity
            FROM indexes i CROSS JOIN unnest(keyword_terms(%(qtext)s)) q
            LEFT JOIN keyword_postings p ON p.index_id = i.id AND p.term = q.lexeme
            WHERE i.id = %(index_id)s AND %(kw_weight)s > 0
        ) words_in_order
        WINDOW w AS (ORDER BY position, word)
    ) neighbours
    WHERE next IS NOT NULL AND next <> word
),
paired AS (
    -- Which of them stand together in each candidate. Only candidates are looked at, so this needs
    -- nothing stored and costs the same at any index size.
    SELECT found.id, found.share * (1 + %(table_boost)s * greatest(numbers.share - %(table_from)s, 0)) AS share
    FROM (
        SELECT f.id, text.terms, sum(a.weight) / (SELECT sum(weight) FROM asked) AS share
        FROM fused f JOIN chunks t ON t.id = f.id
        -- OFFSET 0 makes Postgres prepare a chunk's words once, not again for every pair.
        CROSS JOIN LATERAL (SELECT keyword_terms(coalesce(t.heading, '')) || t.tsv AS terms OFFSET 0) text
        JOIN asked a ON text.terms @@ a.phrase
        GROUP BY f.id, text.terms
    ) found
    CROSS JOIN LATERAL (                -- how much of the chunk is numbers, 0 to 1
        SELECT COALESCE(sum(cardinality(positions)) FILTER (WHERE lexeme ~ '^[-+]?[0-9.,/%%]+$'), 0)::float8
               / sum(cardinality(positions)) AS share
        FROM unnest(found.terms)
    ) numbers
)
SELECT c.id                                  AS chunk_id,
       c.document_id                         AS document_id,
       COALESCE(p.content, c.content)        AS content,
       COALESCE(p.heading, c.heading)        AS heading,
       f.score + %(pair_weight)s * COALESCE(pairs.share, 0) AS score, f.vrank, f.krank, f.sim, c.meta
FROM fused f
JOIN chunks c ON c.id = f.id
LEFT JOIN paired pairs ON pairs.id = f.id
LEFT JOIN chunks p ON p.id = c.parent_id AND %(expand_parents)s
ORDER BY score DESC, f.id
LIMIT %(k)s
"""


EXACT_DISTANCE = "v.embedding <=> %(qvec)s::vector"
# Must match the expression in ingest/ann.py, or Postgres cannot use that index.
ANN_DISTANCE = "v.embedding::halfvec({dim}) <=> %(qvec)s::halfvec({dim})"


def _sql(dim: int, meta_filter: str = "", ann: bool = False) -> str:
    """The retrieval statement. The arms need `chunks` only to filter on metadata.

    A filtered question is always exact: filtering an approximate result can leave fewer hits
    than exist."""
    return SQL.format(
        distance=ANN_DISTANCE.format(dim=dim) if ann and not meta_filter else EXACT_DISTANCE,
        vtable=vector_table_name(dim), meta_filter=meta_filter,
        vec_filter_join="JOIN chunks c ON c.id = v.chunk_id" if meta_filter else "",
        kw_filter_join="JOIN chunks c ON c.id = p.id" if meta_filter else "")


def retrieve(
    *,
    index_id: str,
    embedding_dim: int,
    query_text: str,
    query_vector: np.ndarray,
    k: int = 4,
    hybrid_weight: float = DEFAULT_HYBRID_WEIGHT,
    candidates: int = 30,
    expand_parents: bool = True,
    metadata_filter: dict | None = None,
    mmr_lambda: float = 1.0,
    ann: bool = False,
) -> tuple[list[Hit], float]:
    """Returns (hits, elapsed_ms). One SQL statement: tenant filter, dense ranking,
    keyword ranking, weighted fusion, parent expansion.

    mmr_lambda < 1.0 adds a diversity pass: over-fetch, then pick k results that cover
    DIFFERENT regions rather than crowding the best-matching one. Costs one extra round
    trip only in that it fetches candidate vectors; the selection itself is a small
    matrix op (microseconds at these sizes).

    ann: this index has an approximate vector index (ingest/ann.py), so use it.
    """

    params: dict = {
        "index_id": index_id,
        "qvec": _vec_literal(query_vector),
        "qtext": query_text,
        "k": k,
        "cand": candidates,
        "vectors_per_chunk": VECTORS_PER_CHUNK,
        "row_handicap": ROW_HANDICAP,
        "kw_weight": float(hybrid_weight) * KEYWORD_SCALE,
        "pair_weight": float(hybrid_weight) * KEYWORD_SCALE * PAIR_SHARE,
        "table_boost": TABLE_BOOST,
        "table_from": TABLE_FROM,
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

    sql = _sql(embedding_dim, meta_filter, ann)

    t0 = time.perf_counter()
    if mmr_lambda < 1.0:
        # Over-fetch fused candidates WITH their vectors, then diversify.
        params_over = {**params, "k": max(k * 6, candidates)}
        sql_over = sql.replace(
            "SELECT c.id                                  AS chunk_id,",
            "SELECT c.id AS chunk_id, v2.embedding AS emb,")
        sql_over = sql_over.replace(
            "JOIN chunks c ON c.id = f.id",
            f"JOIN chunks c ON c.id = f.id JOIN {vector_table_name(embedding_dim)} v2 ON v2.chunk_id = c.id AND v2.part = 0")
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
    params = {
        "index_id": index_id, "qvec": _vec_literal(query_vector), "qtext": query_text,
        "k": kw.get("k", 4), "cand": kw.get("candidates", 30),
        "vectors_per_chunk": VECTORS_PER_CHUNK,
        "row_handicap": ROW_HANDICAP,
        "kw_weight": kw.get("hybrid_weight", DEFAULT_HYBRID_WEIGHT) * KEYWORD_SCALE,
        "pair_weight": kw.get("hybrid_weight", DEFAULT_HYBRID_WEIGHT) * KEYWORD_SCALE * PAIR_SHARE,
        "table_boost": TABLE_BOOST,
        "table_from": TABLE_FROM,
        "expand_parents": kw.get("expand_parents", True),
    }
    with conn() as c, c.cursor() as cur:
        cur.execute("EXPLAIN (ANALYZE, BUFFERS) " + _sql(embedding_dim, ann=kw.get("ann", False)),
                    params)
        return [list(r.values())[0] for r in cur.fetchall()]
