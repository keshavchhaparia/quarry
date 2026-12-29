"""All HTTP routes. Collections -> documents -> indexes -> retrieve."""
from __future__ import annotations

import json
import re
import uuid

import numpy as np
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile

from ..adapters.base import CHUNKERS, EMBEDDERS, PARSERS
from ..config import settings
from ..db import conn
from ..ingest import queue
from ..ingest.pipeline import config_hash
from ..retrieval import embedder_pool, query as qmod, rerank as rmod
from ..schemas import (
    CollectionCreate, CollectionOut, DocumentOut, HitOut, IndexCreate, IndexOut, JobOut,
    RetrieveRequest, RetrieveResponse,
)
from ..storage.objects import document_key, sha256, store
from .deps import require_token

router = APIRouter(dependencies=[Depends(require_token)])

# Row count past which the "no ANN index" decision stops being obviously right.
# Measured at 768 dimensions: ~1.2 ms at 10k rows, ~13.8 ms at 100k, ~161 ms at 1M.
ANN_REVIEW_CHUNKS = 100_000


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")[:200] or "kb"


# --------------------------------------------------------------------- collections
@router.post("/collections", response_model=CollectionOut, status_code=201)
def create_collection(body: CollectionCreate):
    cid = str(uuid.uuid4())
    slug = body.slug or _slug(body.name)
    with conn() as c, c.cursor() as cur:
        cur.execute(
            "INSERT INTO collections (id, name, slug, tenant_id, meta) VALUES (%s,%s,%s,%s,%s) "
            "ON CONFLICT (tenant_id, slug) DO NOTHING RETURNING *",
            (cid, body.name, slug, body.tenant_id, json.dumps(body.meta)))
        row = cur.fetchone()
        c.commit()
    if row is None:
        raise HTTPException(409, f"collection '{slug}' already exists for this tenant")
    return CollectionOut(**{**row, "id": str(row["id"]), "active_index_id": None})


@router.get("/collections", response_model=list[CollectionOut])
def list_collections(tenant_id: str = "default", limit: int = 50, offset: int = 0):
    with conn() as c, c.cursor() as cur:
        cur.execute(
            "SELECT c.*, "
            "(SELECT count(*) FROM documents d WHERE d.collection_id=c.id) AS document_count, "
            "(SELECT count(*) FROM indexes i WHERE i.collection_id=c.id) AS index_count "
            "FROM collections c WHERE c.tenant_id=%s ORDER BY c.created_at DESC "
            "LIMIT %s OFFSET %s", (tenant_id, limit, offset))
        rows = cur.fetchall()
    return [CollectionOut(**{**r, "id": str(r["id"]),
                             "active_index_id": str(r["active_index_id"]) if r["active_index_id"] else None})
            for r in rows]


@router.get("/collections/{collection_id}", response_model=CollectionOut)
def get_collection(collection_id: str):
    with conn() as c, c.cursor() as cur:
        cur.execute(
            "SELECT c.*, "
            "(SELECT count(*) FROM documents d WHERE d.collection_id=c.id) AS document_count, "
            "(SELECT count(*) FROM indexes i WHERE i.collection_id=c.id) AS index_count "
            "FROM collections c WHERE c.id=%s", (collection_id,))
        row = cur.fetchone()
    if row is None:
        raise HTTPException(404, "collection not found")
    return CollectionOut(**{**row, "id": str(row["id"]),
                            "active_index_id": str(row["active_index_id"]) if row["active_index_id"] else None})


# ----------------------------------------------------------------------- documents
@router.post("/collections/{collection_id}/documents", response_model=list[DocumentOut],
             status_code=202)
async def upload_documents(collection_id: str, files: list[UploadFile] = File(...)):
    with conn() as c, c.cursor() as cur:
        cur.execute("SELECT id FROM collections WHERE id=%s", (collection_id,))
        if cur.fetchone() is None:
            raise HTTPException(404, "collection not found")

    out: list[DocumentOut] = []
    for f in files:
        data = await f.read()
        digest = sha256(data)
        doc_id = str(uuid.uuid4())
        key = document_key(collection_id, doc_id, f.filename or "upload.bin")

        with conn() as c, c.cursor() as cur:
            cur.execute("SELECT * FROM documents WHERE collection_id=%s AND sha256=%s",
                        (collection_id, digest))
            existing = cur.fetchone()

        if existing:      # same bytes already here — do not re-store or re-parse
            out.append(DocumentOut(**{**existing, "id": str(existing["id"]),
                                      "collection_id": str(existing["collection_id"])}))
            continue

        store().put(key, data)
        with conn() as c, c.cursor() as cur:
            cur.execute(
                "INSERT INTO documents (id, collection_id, filename, mime, byte_size, sha256, "
                "storage_uri) VALUES (%s,%s,%s,%s,%s,%s,%s) RETURNING *",
                (doc_id, collection_id, f.filename or "upload.bin",
                 f.content_type or "application/octet-stream", len(data), digest, key))
            row = cur.fetchone()
            c.commit()

        job_id = queue.enqueue("parse_document", {"document_id": doc_id}, collection_id)
        out.append(DocumentOut(**{**row, "id": str(row["id"]),
                                  "collection_id": str(row["collection_id"]), "job_id": job_id}))
    return out


@router.get("/collections/{collection_id}/documents", response_model=list[DocumentOut])
def list_documents(collection_id: str):
    with conn() as c, c.cursor() as cur:
        cur.execute("SELECT * FROM documents WHERE collection_id=%s ORDER BY created_at",
                    (collection_id,))
        rows = cur.fetchall()
    return [DocumentOut(**{**r, "id": str(r["id"]), "collection_id": str(r["collection_id"])})
            for r in rows]


# ------------------------------------------------------------------------- indexes
@router.post("/collections/{collection_id}/indexes", response_model=IndexOut, status_code=202)
def create_index(collection_id: str, body: IndexCreate):
    cfg = body.config.model_dump()
    embedder_name = cfg.get("embedder", {}).get("name") or settings().default_embedder
    if embedder_name not in EMBEDDERS:
        raise HTTPException(400, f"unknown embedder '{embedder_name}'. "
                                 f"available: {EMBEDDERS.names()}")
    chunker_name = cfg.get("chunker", {}).get("name", "docling_hybrid")
    if chunker_name not in CHUNKERS:
        raise HTTPException(400, f"unknown chunker '{chunker_name}'. "
                                 f"available: {CHUNKERS.names()}")

    dim = EMBEDDERS.create(embedder_name).dim
    chash = config_hash(cfg)

    with conn() as c, c.cursor() as cur:
        cur.execute("SELECT * FROM indexes WHERE collection_id=%s AND config_hash=%s",
                    (collection_id, chash))
        existing = cur.fetchone()
        if existing and existing["status"] in ("ready", "building", "pending"):
            # idempotent: an identical config is not rebuilt
            return _index_out(existing, job_id=None)

        idx_id = str(uuid.uuid4())
        cur.execute(
            "INSERT INTO indexes (id, collection_id, name, config, config_hash, embedder_name, "
            "embedding_dim, status) VALUES (%s,%s,%s,%s,%s,%s,%s,'pending') "
            "ON CONFLICT (collection_id, config_hash) DO UPDATE SET status='pending', error=NULL "
            "RETURNING *",
            (idx_id, collection_id, body.name, json.dumps(cfg), chash, embedder_name, dim))
        row = cur.fetchone()
        c.commit()

    job_id = queue.enqueue("build_index",
                           {"index_id": str(row["id"]),
                            "activate_when_ready": body.activate_when_ready}, collection_id)
    return _index_out(row, job_id=job_id)


def _index_out(row: dict, job_id: str | None, active_id: str | None = None) -> IndexOut:
    return IndexOut(
        id=str(row["id"]), collection_id=str(row["collection_id"]), name=row.get("name"),
        config=row["config"], embedder_name=row["embedder_name"],
        embedding_dim=row["embedding_dim"], status=row["status"],
        chunk_count=row.get("chunk_count", 0), document_count=row.get("document_count", 0),
        build_seconds=row.get("build_seconds"), error=row.get("error"),
        is_active=(active_id is not None and str(row["id"]) == str(active_id)), job_id=job_id)


@router.get("/collections/{collection_id}/indexes", response_model=list[IndexOut])
def list_indexes(collection_id: str):
    with conn() as c, c.cursor() as cur:
        cur.execute("SELECT active_index_id FROM collections WHERE id=%s", (collection_id,))
        col = cur.fetchone()
        if col is None:
            raise HTTPException(404, "collection not found")
        cur.execute("SELECT * FROM indexes WHERE collection_id=%s ORDER BY created_at DESC",
                    (collection_id,))
        rows = cur.fetchall()
    return [_index_out(r, None, col["active_index_id"]) for r in rows]


@router.get("/indexes/{index_id}", response_model=IndexOut)
def get_index(index_id: str):
    with conn() as c, c.cursor() as cur:
        cur.execute("SELECT * FROM indexes WHERE id=%s", (index_id,))
        row = cur.fetchone()
        if row is None:
            raise HTTPException(404, "index not found")
        cur.execute("SELECT active_index_id FROM collections WHERE id=%s", (row["collection_id"],))
        col = cur.fetchone()
    return _index_out(row, None, col["active_index_id"] if col else None)


@router.post("/collections/{collection_id}/activate", response_model=IndexOut)
def activate_index(collection_id: str, index_id: str):
    """Atomic swap. This is how a model or chunking migration ships with zero downtime:
    build the new index alongside the old one, verify it, then flip."""
    with conn() as c, c.cursor() as cur:
        cur.execute("SELECT * FROM indexes WHERE id=%s AND collection_id=%s",
                    (index_id, collection_id))
        idx = cur.fetchone()
        if idx is None:
            raise HTTPException(404, "index not found in this collection")
        if idx["status"] != "ready":
            raise HTTPException(409, f"index is '{idx['status']}', not ready")
        cur.execute("UPDATE collections SET active_index_id=%s, updated_at=now() WHERE id=%s",
                    (index_id, collection_id))
        c.commit()
    return _index_out(idx, None, index_id)


# ------------------------------------------------------------------------ retrieve
@router.post("/retrieve", response_model=RetrieveResponse)
async def retrieve(body: RetrieveRequest):
    if not body.kb_id and not body.index_id:
        raise HTTPException(400, "provide kb_id or index_id")

    with conn() as c, c.cursor() as cur:
        if body.index_id:
            cur.execute("SELECT * FROM indexes WHERE id=%s", (body.index_id,))
            idx = cur.fetchone()
            if idx is None:
                raise HTTPException(404, "index not found")
        else:
            cur.execute(
                "SELECT i.* FROM collections c JOIN indexes i ON i.id = c.active_index_id "
                "WHERE c.id=%s", (body.kb_id,))
            idx = cur.fetchone()
            if idx is None:
                raise HTTPException(409, "collection has no active index")
    if idx["status"] != "ready":
        raise HTTPException(409, f"index is '{idx['status']}', not ready")

    rcfg = (idx["config"] or {}).get("retrieval", {})
    pool = embedder_pool.pool_for(idx["embedder_name"])

    import time
    t0 = time.perf_counter()
    qvec = await pool.encode_one(body.query)
    embed_ms = (time.perf_counter() - t0) * 1000

    k = qmod.clamp_k(body.k, rcfg.get("k"))
    use_reranker = body.rerank if body.rerank is not None else bool(rcfg.get("rerank", False))
    hits, query_ms = qmod.retrieve(
        index_id=str(idx["id"]),
        embedding_dim=idx["embedding_dim"],
        query_text=body.query,
        query_vector=np.asarray(qvec),
        k=max(k, settings().rerank_pool) if use_reranker else k,
        hybrid_weight=(body.hybrid_weight if body.hybrid_weight is not None
                       else rcfg.get("hybrid_weight", qmod.DEFAULT_HYBRID_WEIGHT)),
        candidates=body.candidates or rcfg.get("candidates", qmod.DEFAULT_CANDIDATES),
        expand_parents=(body.expand_parents if body.expand_parents is not None
                        else rcfg.get("expand_parents", True)),
        mmr_lambda=(body.mmr_lambda if body.mmr_lambda is not None
                    else rcfg.get("mmr_lambda", 1.0)),
        metadata_filter=body.metadata_filter,
    )
    timings = {"embed": embed_ms, "query": query_ms}
    if use_reranker:
        t1 = time.perf_counter()
        hits = await rmod.rerank(body.query, hits, k)
        timings["rerank"] = (time.perf_counter() - t1) * 1000
    timings["total"] = sum(timings.values())
    return RetrieveResponse(
        index_id=str(idx["id"]),
        hits=[HitOut(**h.__dict__) for h in hits],
        timings_ms={stage: round(ms, 2) for stage, ms in timings.items()},
    )


# ---------------------------------------------------------------------------- misc
@router.get("/jobs/{job_id}", response_model=JobOut)
def get_job(job_id: str):
    row = queue.get(job_id)
    if row is None:
        raise HTTPException(404, "job not found")
    return JobOut(**{**row, "id": str(row["id"])})


@router.get("/adapters")
def list_adapters():
    """What this deployment can actually do — useful when composing an index config."""
    return {
        "parsers": PARSERS.names(),
        "chunkers": CHUNKERS.names(),
        "embedders": {n: {"dim": EMBEDDERS.create(n).dim} for n in EMBEDDERS.names()},
        "defaults": {"embedder": settings().default_embedder,
                     "chunker": "docling_hybrid", "parser": "docling"},
    }


@router.get("/collections/{collection_id}/quality")
def quality_report(collection_id: str):
    """Ingestion quality, surfaced at upload time rather than discovered in production.

    Motivated by real customer data: a KB whose 7.7MB of HTML yielded ~21,000 characters,
    with the site navigation byte-identical across all eight pages and the specific figures
    callers asked about appearing ZERO times. No retrieval tuning fixes that — but a report
    at upload time does.
    """
    with conn() as c, c.cursor() as cur:
        cur.execute(
            "SELECT id, filename, byte_size, parsed_chars, parse_status, parse_error "
            "FROM documents WHERE collection_id=%s ORDER BY parsed_chars", (collection_id,))
        docs = cur.fetchall()
        # Scope duplicate detection to ONE index — the active one, else the newest ready.
        # Counting across every index of a collection makes two indexes over the same
        # documents look like 50% duplicates, which is an artifact, not a finding.
        cur.execute(
            "SELECT COALESCE(c.active_index_id, "
            "  (SELECT i.id FROM indexes i WHERE i.collection_id=c.id AND i.status='ready' "
            "   ORDER BY i.built_at DESC NULLS LAST LIMIT 1)) AS idx "
            "FROM collections c WHERE c.id=%s", (collection_id,))
        row = cur.fetchone()
        scope_index = row["idx"] if row else None
        if scope_index:
            cur.execute(
                "SELECT count(*) AS n, count(DISTINCT md5(content)) AS distinct_content "
                "FROM chunks WHERE index_id=%s", (scope_index,))
            dup = cur.fetchone()
        else:
            dup = {"n": 0, "distinct_content": 0}

    empty = [d["filename"] for d in docs if d["parse_status"] == "ready" and d["parsed_chars"] < 500]
    failed = [{"filename": d["filename"], "error": d["parse_error"]}
              for d in docs if d["parse_status"] == "failed"]
    total_bytes = sum(d["byte_size"] for d in docs) or 1
    total_chars = sum(d["parsed_chars"] for d in docs)
    n, distinct = (dup["n"] or 0), (dup["distinct_content"] or 0)
    # We deliberately run NO ANN index, because every query filters to one index and an
    # exact scan over ~100-500 rows beats approximate search while avoiding the
    # filtered-ANN degradation that bites multi-tenant systems. That is a decision about a
    # ROW COUNT, and nothing was watching the row count -- we would have discovered we
    # crossed the line by getting slow. Measured at 768 dimensions: 10k rows scan in
    # ~1.2 ms, 100k in ~13.8 ms, 1M in ~161 ms.
    ann_note = None
    if n >= ANN_REVIEW_CHUNKS:
        ann_note = (f"{n:,} chunks in one index — past ~{ANN_REVIEW_CHUNKS:,} an exact "
                    f"scan costs tens of ms. Revisit the no-ANN decision (see stage 5).")

    return {
        "scored_index_id": str(scope_index) if scope_index else None,
        "documents": len(docs),
        "total_bytes": total_bytes,
        "extracted_chars": total_chars,
        "extraction_ratio": round(total_chars / total_bytes, 4),
        "near_empty_sources": empty,
        "failed_sources": failed,
        "duplicate_chunk_ratio": round(1 - (distinct / n), 4) if n else 0.0,
        "chunks_in_scored_index": n,
        "ann_review_threshold": ANN_REVIEW_CHUNKS,
        "warnings": (
            ([f"{len(empty)} source(s) yielded under 500 characters"] if empty else [])
            + ([f"{len(failed)} source(s) failed to parse"] if failed else [])
            + ([f"{round((1-distinct/n)*100)}% of chunks are exact duplicates"]
               if n and distinct / n < 0.9 else [])
            + ([ann_note] if ann_note else [])
        ),
    }
