"""Knowledge-base endpoint for voice-agent platforms that call an external KB as a custom action.

Such an agent consumes an external KB through a **custom action**: a POST to a URL the
agent config names. The contract is owned by the platform, not by us, so this endpoint bends
to it rather than the reverse.

## Never reject a request

The first live run of this endpoint returned **422 on every single call** and the eval
scored 6/102 instead of the expected ~100. The agent was reaching Quarry fine; a strict
Pydantic model was refusing the body.

That is the worst possible failure mode here: mid-conversation, a caller is waiting, and a
validation error produces a wrong answer that looks like bad retrieval. Providers also
change payload shapes without warning, and `args_at_root` vs nested arguments differ
between platform configurations.

So this endpoint accepts a **raw dict** and digs the fields out of wherever they are. If
it truly cannot find a query it returns 200 with an explanatory `context` string, never a
4xx. Being unhelpful is recoverable; being unparseable is not.

Observed shape from a live custom-action agent:

    {"query": "...", "top_k": 5, "kb_id": "...", "custom_action_id": "action_..."}

but variants nest under `args`, `arguments`, `parameters` or `body`, so all are searched.
"""
from __future__ import annotations

import logging
import time
from typing import Any

import numpy as np
from fastapi import APIRouter, Query, Request
from fastapi.responses import JSONResponse

from ..config import settings
from ..db import conn
from ..retrieval import embedder_pool, query as qmod

log = logging.getLogger("quarry.answer")

router = APIRouter(tags=["answer"])

# Places a provider might put the real arguments.
_NEST_KEYS = ("args", "arguments", "parameters", "params", "body", "input", "payload")
_QUERY_KEYS = ("query", "question", "q", "text", "user_query", "search", "utterance")
_KB_KEYS = ("kb_id", "knowledge_base_id", "kbId", "collection_id", "kb")
_TOPK_KEYS = ("top_k", "topK", "k", "limit", "n")


def _dig(payload: dict, keys: tuple[str, ...]) -> Any:
    """Find the first of `keys` at the root or one level inside a known nesting key."""
    for k in keys:
        if isinstance(payload.get(k), (str, int, float)) and str(payload.get(k)).strip():
            return payload[k]
    for nest in _NEST_KEYS:
        inner = payload.get(nest)
        if isinstance(inner, dict):
            for k in keys:
                v = inner.get(k)
                if isinstance(v, (str, int, float)) and str(v).strip():
                    return v
    return None


def _as_int(v: Any, default: int) -> int:
    try:
        return max(1, min(int(v), 50))
    except (TypeError, ValueError):
        return default


def _reply(context: str, chunks: list[dict], kb_id: str | None,
           index_id: str | None, ms: float) -> JSONResponse:
    """Return ONLY the retrieved text to the agent; put telemetry in headers.

    Everything in the body lands in the LLM's context window and it has to read past it.
    Two things were wasteful:

      * `context` and `chunks` carried the SAME text twice — `context` is just the chunks
        joined. That doubled the tokens for no benefit.
      * kb_id / index_id / retrieval_ms / chunk_count are operational facts. Useful to us,
        noise to the model.

    So the body is one field, and the telemetry rides on X-Quarry-* response headers where
    we can still see it (and the platform logs it) without spending the model's attention.
    """
    return JSONResponse(
        content={"context": context},
        headers={
            "X-Quarry-Kb-Id": str(kb_id or ""),
            "X-Quarry-Index-Id": str(index_id or ""),
            "X-Quarry-Retrieval-Ms": str(ms),
            "X-Quarry-Chunk-Count": str(len(chunks)),
        },
    )


@router.post("/answer", response_model=None)
async def answer(request: Request,
                 t: str | None = Query(default=None,
                                       description="shared secret when QUARRY_ANSWER_TOKEN is set"),
                 kb: str | None = Query(default=None,
                                        description="fallback kb_id via query string")) -> JSONResponse:
    """Retrieve knowledge for one agent turn. ALWAYS returns 200 with a `context` string.

    The path is short and unversioned on purpose: it is baked into an agent config in a
    dashboard, and changing it later means editing a live agent.
    """
    t0 = time.perf_counter()

    cfg = settings()
    expected = (getattr(cfg, "answer_token", "") or "").strip()
    # Outside local profile a token is mandatory (boot also refuses empty).
    if not cfg.is_local_profile and not expected:
        log.warning("answer call rejected: QUARRY_ANSWER_TOKEN unset outside local profile")
        return _reply("Knowledge base is not accessible for this request.", [], None, None, 0.0)
    if expected and t != expected:
        log.warning("answer call with bad/missing token")
        return _reply("Knowledge base is not accessible for this request.", [], None, None, 0.0)

    try:
        payload = await request.json()
    except Exception:                                          # noqa: BLE001
        payload = {}
    if not isinstance(payload, dict):
        payload = {}

    question = _dig(payload, _QUERY_KEYS)
    kb_id = _dig(payload, _KB_KEYS) or kb or (settings().default_kb_id or None)

    if not question:
        # Log the shape so an unexpected provider payload is diagnosable from one line,
        # instead of a silent wall of 422s like the first live run produced.
        log.warning("answer call with no question; payload keys=%s", sorted(payload)[:12])
        return _reply("No question was provided.", [], kb_id, None,
                      round((time.perf_counter() - t0) * 1000, 2))
    if not kb_id:
        log.warning("answer call with no kb_id; payload keys=%s", sorted(payload)[:12])
        return _reply("No knowledge base was specified.", [], None, None,
                      round((time.perf_counter() - t0) * 1000, 2))

    question = str(question)

    with conn() as c, c.cursor() as cur:
        cur.execute(
            "SELECT i.* FROM collections col JOIN indexes i ON i.id = col.active_index_id "
            "WHERE col.id::text = %s", (str(kb_id),))
        idx = cur.fetchone()
    if idx is None or idx["status"] != "ready":
        log.warning("answer call for kb_id=%s with no ready active index", kb_id)
        return _reply("No information is available for this knowledge base.", [], str(kb_id),
                      None, round((time.perf_counter() - t0) * 1000, 2))

    rcfg = (idx["config"] or {}).get("retrieval", {})
    # Default 3 to match a typical platform-hosted KB's default (top_k: 3), so a
    # comparison measures retrieval and not how much text each side happened to send.
    # Resolution and bounding are shared with /v1/retrieve so the two endpoints cannot
    # disagree about the same knowledge base.
    k = qmod.clamp_k(_dig(payload, _TOPK_KEYS), rcfg.get("k"))

    try:
        pool = embedder_pool.pool_for(idx["embedder_name"])
        qvec = await pool.encode_one(question)
        hits, _ = qmod.retrieve(
            index_id=str(idx["id"]), embedding_dim=idx["embedding_dim"],
            query_text=question, query_vector=np.asarray(qvec), k=k,
            hybrid_weight=rcfg.get("hybrid_weight", qmod.DEFAULT_HYBRID_WEIGHT),
            candidates=rcfg.get("candidates", 30),
            expand_parents=rcfg.get("expand_parents", True))
    except Exception as exc:                                   # noqa: BLE001
        log.exception("retrieval failed for kb_id=%s", kb_id)
        return _reply(f"Knowledge lookup temporarily unavailable ({type(exc).__name__}).",
                      [], str(kb_id), str(idx["id"]),
                      round((time.perf_counter() - t0) * 1000, 2))

    parts = [(f"{h.heading}\n{h.content}" if h.heading else h.content) for h in hits]
    elapsed = round((time.perf_counter() - t0) * 1000, 2)
    # Never log raw query text at INFO (PII / customer utterances).
    import hashlib
    q_fp = hashlib.sha256(question.encode()).hexdigest()[:12]
    log.info("answer kb q_len=%d q_fp=%s kb=%s idx=%s k=%d hits=%d %.1fms",
             len(question), q_fp, str(kb_id)[:8], str(idx["id"])[:8], k, len(hits), elapsed)

    return _reply(
        "\n\n---\n\n".join(parts) or "No relevant information found in the knowledge base.",
        [{"content": h.content, "heading": h.heading, "score": round(h.score, 6),
          "document": str(h.document_id)} for h in hits],
        str(kb_id), str(idx["id"]), elapsed)
