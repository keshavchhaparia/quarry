"""Object storage for original uploads and cached parser output.

Keeping the parsed output matters more than it looks: a PDF costs ~7s to parse and ~0s to
re-chunk. Because indexes are rebuilt often (different chunkers, different embedders),
caching the parse turns an expensive experiment into a cheap one.
"""
from __future__ import annotations

import hashlib
import io
import os
from pathlib import Path
from typing import Protocol

from ..config import settings


class ObjectStore(Protocol):
    def put(self, key: str, data: bytes) -> str: ...
    def get(self, key: str) -> bytes: ...
    def delete(self, key: str) -> None: ...
    def exists(self, key: str) -> bool: ...


class LocalStore:
    def __init__(self, root: str) -> None:
        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        p = (self.root / key).resolve()
        if not str(p).startswith(str(self.root)):
            raise ValueError(f"path traversal rejected: {key}")
        return p

    def put(self, key: str, data: bytes) -> str:
        p = self._path(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        return f"file://{p}"

    def get(self, key: str) -> bytes:
        return self._path(key).read_bytes()

    def delete(self, key: str) -> None:
        self._path(key).unlink(missing_ok=True)

    def exists(self, key: str) -> bool:
        return self._path(key).exists()


class S3Store:
    def __init__(self, bucket: str, endpoint: str = "", region: str = "") -> None:
        import boto3
        self.bucket = bucket
        self.client = boto3.client(
            "s3",
            endpoint_url=endpoint or None,
            region_name=region or None,
        )

    def put(self, key: str, data: bytes) -> str:
        self.client.upload_fileobj(io.BytesIO(data), self.bucket, key)
        return f"s3://{self.bucket}/{key}"

    def get(self, key: str) -> bytes:
        buf = io.BytesIO()
        self.client.download_fileobj(self.bucket, key, buf)
        return buf.getvalue()

    def delete(self, key: str) -> None:
        self.client.delete_object(Bucket=self.bucket, Key=key)

    def exists(self, key: str) -> bool:
        from botocore.exceptions import ClientError
        try:
            self.client.head_object(Bucket=self.bucket, Key=key)
            return True
        except ClientError:
            return False


# A knowledge-base document is a manual or a spreadsheet, not a video. Above this the
# right answer is S3, and failing loudly here beats discovering it through WAL bloat and
# slow backups months later.
MAX_OBJECT_BYTES = 256 * 1024 * 1024


class PostgresStore:
    """Objects in the database we already depend on.

    Chosen over `local` because local is BOTH ephemeral and unshared: with no volume
    attached the container filesystem is wiped on deploy, and api and worker have separate
    filesystems, so a document uploaded through the API was never readable by the worker
    that had to parse it. Both bit us -- the source PDFs were lost, and re-indexing failed
    with "No such file or directory".

    Chosen over `s3` because s3 needs a bucket, credentials and a spend decision, and this
    needs none: Postgres is already durable, already shared by both services, already in
    the backup, and transactional with the rows that reference these objects. For a corpus
    of manuals and spreadsheets that is the right trade. It is NOT the right trade for
    large media -- see MAX_OBJECT_BYTES.
    """

    def put(self, key: str, data: bytes) -> str:
        if len(data) > MAX_OBJECT_BYTES:
            raise ValueError(
                f"object {key} is {len(data) / 1e6:.0f} MB, over the "
                f"{MAX_OBJECT_BYTES / 1e6:.0f} MB limit for the postgres backend. "
                f"Use QUARRY_STORAGE_BACKEND=s3 for objects this size.")
        from ..db import conn
        with conn() as c, c.cursor() as cur:
            cur.execute(
                "INSERT INTO objects (key, data, size_bytes) VALUES (%s, %s, %s) "
                "ON CONFLICT (key) DO UPDATE SET data = EXCLUDED.data, "
                "size_bytes = EXCLUDED.size_bytes, created_at = now()",
                (key, data, len(data)))
            c.commit()
        return f"pg://objects/{key}"

    def get(self, key: str) -> bytes:
        from ..db import conn
        with conn() as c, c.cursor() as cur:
            cur.execute("SELECT data FROM objects WHERE key = %s", (key,))
            row = cur.fetchone()
        if row is None:
            raise FileNotFoundError(f"object not found: {key}")
        return bytes(row["data"])

    def delete(self, key: str) -> None:
        from ..db import conn
        with conn() as c, c.cursor() as cur:
            cur.execute("DELETE FROM objects WHERE key = %s", (key,))
            c.commit()

    def exists(self, key: str) -> bool:
        from ..db import conn
        with conn() as c, c.cursor() as cur:
            cur.execute("SELECT 1 FROM objects WHERE key = %s", (key,))
            return cur.fetchone() is not None


_store: ObjectStore | None = None


def store() -> ObjectStore:
    global _store
    if _store is None:
        cfg = settings()
        backend = (cfg.storage_backend or "").strip().lower()
        if backend == "s3":
            _store = S3Store(cfg.s3_bucket, cfg.s3_endpoint, cfg.s3_region)
        elif backend == "postgres":
            _store = PostgresStore()
        elif backend == "local":
            if not cfg.is_local_profile:
                raise RuntimeError(
                    "refusing LocalStore outside local profile; use postgres or s3"
                )
            _store = LocalStore(cfg.storage_local_path)
        else:
            raise RuntimeError(
                f"unknown QUARRY_STORAGE_BACKEND={cfg.storage_backend!r}; "
                "expected local|postgres|s3 (unknown must not fall through to LocalStore)"
            )
    return _store


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def document_key(collection_id: str, doc_id: str, filename: str) -> str:
    ext = os.path.splitext(filename)[1] or ".bin"
    return f"collections/{collection_id}/documents/{doc_id}/original{ext}"


def parsed_key(collection_id: str, doc_id: str, parser: str) -> str:
    return f"collections/{collection_id}/documents/{doc_id}/parsed.{parser}.json"


def figure_key(collection_id: str, doc_id: str, n: int) -> str:
    return f"collections/{collection_id}/documents/{doc_id}/figures/{n}.png"
