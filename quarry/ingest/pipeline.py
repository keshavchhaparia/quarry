"""The ingestion pipeline: parse -> chunk -> enrich -> embed -> store.

Runs in the ingest-worker, NEVER in the query-api. A bulk job embedding 50,000 chunks
saturates every core it can reach; sharing a process with the query path would push live
retrieval from ~10ms into the hundreds.
"""
from __future__ import annotations

import hashlib
import json
import logging
import time
from datetime import datetime, timezone

from ..adapters.base import CHUNKERS, EMBEDDERS, PARSERS, ParsedDoc, RawChunk
from .ann import build_ann_index, drop_ann_index
from .enrich import apply_contextual, apply_parent_child
from .figures import attach
from .language import choose_embedder, sampled
from .table_rows import row_texts
from ..config import settings
from ..db import conn
from ..models import vector_table_name
from ..storage.objects import document_key, figure_key, parsed_key, store

log = logging.getLogger("quarry.pipeline")


# Bump when chunker / enrichment / embedding BEHAVIOUR changes in a way that would
# produce different chunks from the same config. It is mixed into config_hash so a code
# fix invalidates existing indexes instead of silently reusing them.
#
# This has bitten three times: parent-child was fixed but the rebuild returned the old
# degenerate index; heading-awareness was added to the recursive chunker and two
# consecutive rebuilds still produced 0 headings. In each case the config was byte
# identical, so the build was treated as already done.
PIPELINE_VERSION = 10


def config_hash(config: dict) -> str:
    """Stable hash of an index config PLUS the pipeline version.

    Idempotency is the point — asking for an identical build twice should not redo the
    work. But hashing only the config makes the build system blind to code changes: fix a
    chunker, request the same config, and you get the OLD index back with no error.
    """
    payload = {"config": config, "pipeline_version": PIPELINE_VERSION}
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


# Cheapest-capable-first. Docling is excellent but expensive — it loads layout and table
# models and took 72s on an 8KB markdown file when it was tried first. Formats that carry
# their own structure (markdown, plain text) must never reach it. HTML and PDF still do,
# because there Docling earns its cost: it strips navigation boilerplate and extracted
# 44-62% more real text than naive stripping on real customer pages.
PARSER_PREFERENCE = ("markdown", "plaintext", "docling", "html_strip")


def pick_parser(mime: str, filename: str, requested: str | None) -> str:
    if requested:
        if requested not in PARSERS:
            raise ValueError(f"unknown parser '{requested}'. available: {PARSERS.names()}")
        return requested
    for name in PARSER_PREFERENCE:
        if name in PARSERS and PARSERS.create(name).supports(mime, filename):
            return name
    return "plaintext"


# --------------------------------------------------------------------------- parse
def parse_document(document_id: str, parser_name: str | None = None) -> dict:
    """Parse one document and cache the result.

    Idempotent on (parser name, PIPELINE_VERSION). The version matters: caching on the
    parser NAME alone means improving the parser has no effect on any document already
    ingested, silently and forever, because "docling" still equals "docling".

    This is the same defect as config_hash hashing config but not code, which silently
    served a stale index three separate times before PIPELINE_VERSION was mixed in. It
    was still present here, one layer down, and would have swallowed the caption and
    per-page-OCR fixes on every existing document.

    The lesson generalises past this repo: **any cache keyed on a name rather than on a
    version of the code behind that name will go stale invisibly.**
    """
    with conn() as c, c.cursor() as cur:
        cur.execute("SELECT * FROM documents WHERE id=%s", (document_id,))
        doc = cur.fetchone()
    if doc is None:
        raise ValueError(f"document {document_id} not found")

    chosen = pick_parser(doc["mime"], doc["filename"], parser_name)
    cached_ver = (doc.get("meta") or {}).get("pipeline_version")
    if (doc["parse_status"] == "ready"
            and doc["parser_name"] == chosen
            and cached_ver == PIPELINE_VERSION):
        return {"document_id": document_id, "cached": True, "chars": doc["parsed_chars"]}
    if doc["parse_status"] == "ready" and cached_ver != PIPELINE_VERSION:
        log.info("re-parsing %s: cached at pipeline_version=%s, now %s",
                 document_id, cached_ver, PIPELINE_VERSION)

    with conn() as c, c.cursor() as cur:
        cur.execute("UPDATE documents SET parse_status='parsing', parse_error=NULL WHERE id=%s",
                    (document_id,))
        c.commit()

    try:
        raw = store().get(document_key(str(doc["collection_id"]), document_id, doc["filename"]))
        parsed = PARSERS.create(chosen).parse(raw, doc["filename"], {"mime": doc["mime"]})
        # Stamp the code version alongside the output so the cache check above can tell
        # "parsed by docling" from "parsed by THIS docling".
        parsed.meta["pipeline_version"] = PIPELINE_VERSION
        key = parsed_key(str(doc["collection_id"]), document_id, chosen)
        store().put(key, json.dumps(
            {"text": parsed.text, "native": parsed.native,
             "native_kind": parsed.native_kind, "meta": parsed.meta}).encode())
        for n, png in parsed.figures.items():
            store().put(figure_key(str(doc["collection_id"]), document_id, n), png)

        with conn() as c, c.cursor() as cur:
            cur.execute(
                "UPDATE documents SET parse_status='ready', parser_name=%s, parsed_uri=%s, "
                "parsed_chars=%s, parsed_at=now(), meta = meta || %s::jsonb WHERE id=%s",
                (chosen, key, len(parsed.text), json.dumps(parsed.meta), document_id),
            )
            c.commit()
        return {"document_id": document_id, "cached": False, "chars": len(parsed.text),
                "parser": chosen}
    except Exception as exc:                     # noqa: BLE001
        with conn() as c, c.cursor() as cur:
            cur.execute("UPDATE documents SET parse_status='failed', parse_error=%s WHERE id=%s",
                        (str(exc)[:2000], document_id))
            c.commit()
        raise


def load_parsed(doc_row: dict) -> ParsedDoc:
    payload = json.loads(store().get(doc_row["parsed_uri"]).decode())
    return ParsedDoc(text=payload["text"], native=payload.get("native"),
                     native_kind=payload.get("native_kind"), meta=payload.get("meta", {}))


# --------------------------------------------------------------------------- build
def build_keyword_postings(cur, index_id: str) -> None:
    """Score every word of an index's chunks for BM25 (migrations/009_file_names.sql)."""
    cfg = settings()
    cur.execute("SELECT build_keyword_postings(%s, %s, %s, %s, %s)",
                (index_id, cfg.keyword_k1, cfg.keyword_b, cfg.keyword_max_postings, cfg.keyword_name_mentions))


def build_index_words(cur, index_id: str) -> None:
    """List the words an index uses, for spelling correction (migrations/009_file_names.sql)."""
    cur.execute("SELECT build_index_words(%s)", (index_id,))


def backfill_keywords() -> int:
    """Give indexes built by an older version their keyword scores and word lists. Returns how
    many builds that took."""
    return _backfill("keyword_postings", build_keyword_postings) + _backfill("index_words", build_index_words)


def _backfill(table: str, build) -> int:
    """One transaction per index, so an upgrade that is cut off continues where it stopped."""
    with conn() as c, c.cursor() as cur:
        cur.execute("SELECT id FROM indexes i WHERE status = 'ready' AND chunk_count > 0 "
                    f"AND NOT EXISTS (SELECT 1 FROM {table} k WHERE k.index_id = i.id)")
        missing = [row["id"] for row in cur.fetchall()]
    for index_id in missing:
        with conn() as c, c.cursor() as cur:
            build(cur, index_id)
            c.commit()
    return len(missing)


def embedding_text(chunk: RawChunk, context: str | None = None, include_heading: bool = True) -> str:
    """What is embedded for a chunk: its heading path, any generated context, then its content.

    Without the heading, a chunk that is a bare table of temperatures embeds as anonymous numbers
    and loses to sections that merely mention temperature. This gives most of the benefit of
    contextual retrieval from structure the document already has, with no model call.
    """
    heading = chunk.heading if include_heading else None
    return "\n\n".join([*(part.strip() for part in (heading, context) if part), chunk.content])


def build_index(index_id: str) -> dict:
    """Chunk, enrich and embed every ready document in the collection into this index."""
    t0 = time.perf_counter()
    with conn() as c, c.cursor() as cur:
        cur.execute("SELECT * FROM indexes WHERE id=%s", (index_id,))
        idx = cur.fetchone()
    if idx is None:
        raise ValueError(f"index {index_id} not found")

    cfg = idx["config"]
    chunker_cfg = cfg.get("chunker", {"name": "docling_hybrid", "params": {}})
    enrich_cfg = cfg.get("enrich", {})
    embedder_cfg = cfg.get("embedder", {})
    embedder_name = idx["embedder_name"]

    with conn() as c, c.cursor() as cur:
        cur.execute("UPDATE indexes SET status='building', error=NULL WHERE id=%s", (index_id,))
        c.commit()

    try:
        with conn() as c, c.cursor() as cur:
            cur.execute(
                "SELECT * FROM documents WHERE collection_id=%s AND parse_status='ready' "
                "ORDER BY created_at", (idx["collection_id"],))
            docs = cur.fetchall()
        if not docs:
            raise ValueError("no parsed documents in this collection")

        chunker = CHUNKERS.create(chunker_cfg["name"])
        if embedder_cfg.get("by_language"):
            with conn() as c, c.cursor() as cur:
                embedder_name = choose_embedder(cur, embedder_cfg["name"], [load_parsed(d).text for d in sampled(docs)])
                cur.execute("UPDATE indexes SET embedder_name=%s, embedding_dim=%s WHERE id=%s",
                            (embedder_name, EMBEDDERS.create(embedder_name).dim, index_id))
                c.commit()
        embedder = EMBEDDERS.create(embedder_name)
        dim = embedder.dim
        if not embedder_cfg.get("by_language") and dim != idx["embedding_dim"]:
            raise ValueError(
                f"embedder '{embedder_name}' has dim {dim}, index expects {idx['embedding_dim']}")
        vtable = vector_table_name(dim)

        total_chunks = total_vectors = 0
        # Clear any partial build so a retry is clean.
        drop_ann_index(index_id)
        with conn() as c, c.cursor() as cur:
            cur.execute("DELETE FROM chunks WHERE index_id=%s", (index_id,))
            c.commit()

        for doc in docs:
            parsed = load_parsed(doc)
            params = chunker_cfg.get("params", {})

            if enrich_cfg.get("parent_child"):
                raw_chunks = apply_parent_child(
                    parsed, chunker_cfg["name"], params,
                    child_tokens=int(params.get("max_tokens", 160)),
                    parent_multiple=int(enrich_cfg.get("parent_multiple", 3)),
                    strategy=enrich_cfg.get("parent_strategy", "section"))
            else:
                raw_chunks = chunker.chunk(parsed, params)
            if not raw_chunks:
                continue
            attach(raw_chunks, parsed.meta.get("figures", []), str(doc["id"]))

            contexts = (apply_contextual(raw_chunks, parsed,
                                         enrich_cfg.get("contextual_model", "gpt-4.1-mini"))
                        if enrich_cfg.get("contextual") else [None] * len(raw_chunks))

            # Parents are STORED but never EMBEDDED — they exist only to be returned in
            # place of the child that matched. Embedding them would put them in
            # competition with their own children.
            embed_idx = [i for i, rc in enumerate(raw_chunks) if not rc.is_parent]
            include_heading = enrich_cfg.get("heading_prefix", True)
            texts = [embedding_text(raw_chunks[i], contexts[i], include_heading) for i in embed_idx]
            owners = [(i, 0) for i in embed_idx]            # (chunk, part): 0 is the chunk itself
            for i in embed_idx:
                rows = row_texts(raw_chunks[i].content)     # 1, 2, ... are its table rows
                texts += rows
                owners += [(i, part) for part in range(1, len(rows) + 1)]

            batch = settings().ingest_embed_batch
            vectors = []
            for i in range(0, len(texts), batch):
                vectors.extend(embedder.encode(texts[i:i + batch], is_query=False))

            with conn() as c, c.cursor() as cur:
                ids = []
                for rc, ctx in zip(raw_chunks, contexts):
                    cur.execute(
                        "INSERT INTO chunks (index_id, document_id, ordinal, heading, content, "
                        "context, token_count, meta) VALUES (%s,%s,%s,%s,%s,%s,%s,%s) RETURNING id",
                        (index_id, doc["id"], rc.ordinal, rc.heading, rc.content, ctx,
                         rc.token_count, json.dumps({**rc.meta, "filename": doc["filename"]})),
                    )
                    ids.append(cur.fetchone()["id"])

                # parent-child: ordinals index into raw_chunks, so they map straight onto ids
                for rc, cid in zip(raw_chunks, ids):
                    if rc.parent_ordinal is not None and rc.parent_ordinal < len(ids):
                        cur.execute("UPDATE chunks SET parent_id=%s WHERE id=%s",
                                    (ids[rc.parent_ordinal], cid))

                # vectors only for the chunks we embedded (children, or everything when
                # parent-child is off), and for the table rows in them
                with cur.copy(
                    f"COPY {vtable} (chunk_id, index_id, part, embedding) FROM STDIN"
                ) as cp:
                    for (pos, part), vec in zip(owners, vectors):
                        cp.write_row((ids[pos], index_id, part,
                                      "[" + ",".join(f"{x:.6f}" for x in vec) + "]"))
                c.commit()
            total_chunks += len(ids)
            total_vectors += len(vectors)

        with conn() as c, c.cursor() as cur:
            build_keyword_postings(cur, index_id)
            build_index_words(cur, index_id)
            c.commit()
        build_ann_index(index_id, dim, total_vectors)

        elapsed = time.perf_counter() - t0
        with conn() as c, c.cursor() as cur:
            cur.execute(
                "UPDATE indexes SET status='ready', chunk_count=%s, document_count=%s, "
                "build_seconds=%s, built_at=now() WHERE id=%s",
                (total_chunks, len(docs), elapsed, index_id))
            cur.execute(f"ANALYZE {vtable}")
            cur.execute("ANALYZE keyword_postings, index_words")
            c.commit()
        return {"index_id": index_id, "chunks": total_chunks, "documents": len(docs),
                "seconds": round(elapsed, 2)}

    except Exception as exc:                     # noqa: BLE001
        with conn() as c, c.cursor() as cur:
            cur.execute("UPDATE indexes SET status='failed', error=%s WHERE id=%s",
                        (str(exc)[:2000], index_id))
            c.commit()
        raise
