from __future__ import annotations

from fastapi import Header, HTTPException

from ..config import settings


async def require_token(authorization: str = Header(default="")) -> str:
    token = authorization.removeprefix("Bearer ").strip()
    if token not in settings().token_set:
        raise HTTPException(status_code=401, detail="invalid or missing bearer token")
    return token
