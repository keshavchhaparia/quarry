"""Self-probe: measure what a CALLER sees, from inside the same region.

Every wall-clock number we had was timed from a laptop in India, which adds 300-800 ms of
geography and answers nothing about what a voice agent calling us experiences. The handler's own
timing is trustworthy but incomplete: it starts after FastAPI has parsed the request and
stops before the response leaves, so it excludes TLS, Railway's edge proxy, and the network.

This endpoint closes that gap the only way available without renting a box next door: the
service calls its own PUBLIC url, so the request goes container -> internet -> Railway edge
-> back into the container. Subtracting the handler's self-reported time from that wall
clock leaves **edge + TLS + loopback network**, measured with geography ~0.

That is an UPPER bound on the proxy cost a colocated caller pays, because a real caller
does not pay the outbound container->edge leg. What it still cannot tell us is the
caller's own RTT to the edge, which depends on where the voice platform runs.
"""
from __future__ import annotations

import asyncio
import math
import os
import time

import httpx
from fastapi import APIRouter, Query
from fastapi.responses import JSONResponse

from ..config import settings

router = APIRouter(tags=["probe"])


def _pct(v: list[float], q: float) -> float:
    if not v:
        return 0.0
    s = sorted(v)
    return round(s[min(len(s) - 1, max(0, math.ceil(q / 100 * len(s)) - 1))], 1)


@router.get("/_probe", response_model=None)
async def selfprobe(
    t: str | None = Query(default=None, description="same shared secret as /answer"),
    n: int = Query(default=40, ge=1, le=200),
    concurrency: int = Query(default=1, ge=1, le=32),
    kb: str | None = Query(default=None),
    host: str | None = Query(default=None, description="override the public host"),
) -> JSONResponse:
    cfg = settings()
    # Lock down in deployed environments: /_probe fans out load and is a footgun in prod.
    if not cfg.is_local_profile:
        return JSONResponse(status_code=404, content={"error": "not found"})
    expected = getattr(cfg, "answer_token", "") or ""
    if expected and t != expected:
        return JSONResponse(status_code=403, content={"error": "bad token"})

    domain = host or os.environ.get("RAILWAY_PUBLIC_DOMAIN", "")
    if not domain:
        return JSONResponse(status_code=400,
                            content={"error": "no public domain; pass ?host="})
    kb_id = kb or (settings().default_kb_id or "")
    url = f"https://{domain}/answer?t={t}"

    wall: list[float] = []
    sem = asyncio.Semaphore(concurrency)

    async with httpx.AsyncClient(timeout=30.0) as client:
        # Warm one connection first so TLS handshake cost is not counted as latency on
        # every sample -- a real agent reuses its connection across turns.
        await client.post(url, json={"query": "probe warmup", "kb_id": kb_id})

        async def one(i: int) -> None:
            async with sem:
                t0 = time.perf_counter()
                try:
                    await client.post(url, json={
                        "query": f"selfprobe {i:04d} battery charging temperature range",
                        "kb_id": kb_id})
                    wall.append((time.perf_counter() - t0) * 1000)
                except Exception:                                  # noqa: BLE001
                    pass

        await asyncio.gather(*(one(i) for i in range(n)))

    return JSONResponse(content={
        "samples": len(wall),
        "concurrency": concurrency,
        "note": "wall-clock as seen by a caller INSIDE the region; includes edge + TLS. "
                "Subtract the handler time from the logs to isolate proxy overhead.",
        "wall_ms": {f"p{q}": _pct(wall, q) for q in (50, 75, 90, 95, 99)}
                   | {"min": round(min(wall), 1) if wall else 0,
                      "max": round(max(wall), 1) if wall else 0},
    })
