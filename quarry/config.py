"""Runtime configuration. Everything is env-driven; nothing is hard-coded per environment."""
from __future__ import annotations

import os
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict

_LOCAL_ENV_NAMES = frozenset({"development", "dev", "local", "test"})
_PROD_ENV_NAMES = frozenset({"prod", "production"})
_FORBIDDEN_PROD_TOKENS = frozenset({"", "dev-token"})


def _raw_env_name() -> str:
    """Prefer QUARRY_ENV, then platform env vars.

    Fail closed: unset defaults to production so missing Railway vars cannot unlock
    local storage / weak tokens (Needle: development default was theater).
    """
    for key in ("QUARRY_ENV", "RAILWAY_ENVIRONMENT", "ENV", "ENVIRONMENT"):
        v = (os.environ.get(key) or "").strip()
        if v:
            return v
    return "production"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="QUARRY_", env_file=".env", extra="ignore")

    # database
    database_url: str = "postgresql://localhost:5432/quarry"
    db_schema: str = "quarry"
    db_pool_size: int = 10

    # redis / queue
    redis_url: str = "redis://localhost:6379/0"
    queue_name: str = "quarry:jobs"
    queue_visibility_timeout_s: int = 1800
    queue_max_attempts: int = 5

    # object storage — local is DEV/single-process only; prod uses postgres (shared).
    storage_backend: str = "local"
    storage_local_path: str = "./.data/objects"
    s3_bucket: str = ""
    s3_endpoint: str = ""
    s3_region: str = ""

    # embedding
    default_embedder: str = "granite-small"
    # Used instead for documents that are not in English, when the default reads only English and the
    # index names no embedder. Empty turns this off.
    multilingual_embedder: str = "granite-multilingual"
    # Extra wait before each batch, to gather more questions. 0, because questions that arrive during
    # an encode already form the next batch, and a wait is added to every question on a quiet service.
    embed_batch_window_ms: int = 0
    embed_max_batch: int = 32
    embed_warm_on_boot: bool = True
    # Explicit, because sentence-transformers picks Apple's GPU when it finds one, and that takes
    # hundreds of ms to wake after a pause. "cuda" suits a GPU host or a bulk ingest worker.
    embed_device: str = "cpu"

    # reranking, the "accurate" mode (off unless an index or a request asks; retrieval/rerank.py)
    rerank_model: str = "cross-encoder/ettin-reranker-32m-v1"
    rerank_device: str = "cpu"
    rerank_pool: int = 20                # candidates the reranker reads
    rerank_max_length: int = 512         # tokens per question and candidate
    # Load it at boot, so the first request that asks for it does not wait. Costs memory.
    rerank_warm_on_boot: bool = False

    # ingestion
    ingest_embed_batch: int = 64
    ingest_concurrency: int = 1

    # images kept with their chunks (ingest/figures.py). Pixels of the saved image.
    figure_scale: float = 2.0            # PDF pages are drawn at 72 dpi times this
    figure_min_px: int = 128             # shorter side; smaller ones are icons and bullets
    figure_max_px: int = 2000            # longer side; larger ones are scaled down
    figure_max_text: int = 1000          # characters of printed labels kept per image

    # keyword search (BM25, scored when an index is built)
    keyword_k1: float = 1.5              # how fast repeating a word stops adding to the score
    keyword_b: float = 0.75              # how much long chunks are marked down
    # Chunks kept per word, best first. Bounds the cost of a common word at any index size; 2,000
    # scored the same as keeping all of them on indexes of 12,000 and 17,000 chunks.
    keyword_max_postings: int = 2000
    # A chunk gets each word of its file's name that it lacks, as if it used the word this often. More
    # still helped a little (12 found another 1% of answers), but lengthens every chunk.
    keyword_name_mentions: int = 5

    # correcting misspelt questions (retrieval/spelling.py)
    spelling_min_length: int = 5         # shorter words are never changed
    spelling_min_seen: int = 5           # how often the index must use a word before it corrects to it

    # Approximate vector search, built by itself for large indexes only (ingest/ann.py). At 13,000
    # chunks it lost 0.0025 nDCG@10 on near-identical tables to save 6 ms; at 72,000 it lost 0.0016
    # and saved 31 ms.
    ann_min_chunks: int = 50_000
    ann_ef_search: int = 400             # how widely each question searches; higher is more exact.
    # On 285,000 chunks of mixed topics 200 found 93% of the true nearest chunks and 400 found 97%,
    # for 2 ms more. Mixed topics are the hard case: a narrow search gets stuck in the wrong one.
    ann_build_memory: str = "512MB"      # Postgres maintenance_work_mem while building

    # api — empty by default; set QUARRY_API_TOKENS explicitly outside local profile.
    api_tokens: str = ""
    # Required outside local for /answer (voice platforms' custom actions cannot send Authorization headers).
    answer_token: str = ""
    default_kb_id: str = ""
    log_level: str = "INFO"

    # Explicit env override; if unset we fall back to platform env vars via resolved_env.
    env: str = ""
    # Optional explicit profile: "local" forces local-dev rules even on a named env.
    profile: str = ""

    # readiness embedder probe cache (seconds)
    ready_embedder_cache_s: int = 45

    @property
    def token_set(self) -> set[str]:
        return {t.strip() for t in self.api_tokens.split(",") if t.strip()}

    @property
    def resolved_env(self) -> str:
        return (self.env or _raw_env_name()).strip().lower()

    @property
    def is_local_profile(self) -> bool:
        """True only for an *explicit* local unlock — never via unset defaults.

        Needle: only QUARRY_ENV=local or QUARRY_PROFILE=local unlocks weak modes.
        development/dev/test names alone are NOT enough (unset→development was a fail-open).
        """
        if (self.profile or "").strip().lower() == "local":
            return True
        return self.resolved_env == "local"

    @property
    def is_prod(self) -> bool:
        return self.resolved_env in _PROD_ENV_NAMES

    def validate_for_boot(self, role: str) -> None:
        """Refuse unsafe defaults outside the local profile. Call from api/worker entrypoints.

        role has no default — callers must pass api|worker explicitly.
        """
        role_n = (role or "").strip().lower()
        if role_n not in {"api", "worker"}:
            raise SystemExit(
                "QUARRY_ROLE / boot role must be 'api' or 'worker' "
                f"(got {role!r}; no default — unset worker used to become a second API)."
            )

        railway_env = (os.environ.get("RAILWAY_ENVIRONMENT") or "").strip()
        if railway_env and self.is_local_profile:
            raise SystemExit(
                f"QUARRY_ENV/PROFILE=local is forbidden when RAILWAY_ENVIRONMENT={railway_env!r} "
                "is set."
            )

        if self.is_local_profile:
            return

        backend = (self.storage_backend or "").strip().lower()
        if backend not in {"postgres", "s3"}:
            raise SystemExit(
                f"Refusing to boot outside local profile with QUARRY_STORAGE_BACKEND={self.storage_backend!r} "
                "(must be postgres or s3 — local/unknown/typo would be ephemeral and unshared). "
                "For single-process local dev set QUARRY_ENV=local or QUARRY_PROFILE=local."
            )

        if role_n == "api":
            tokens = self.token_set
            if not tokens or tokens & _FORBIDDEN_PROD_TOKENS or "dev-token" in tokens:
                raise SystemExit(
                    "Refusing to boot API outside local profile: QUARRY_API_TOKENS must be "
                    "set to a non-empty value that is not 'dev-token'."
                )
            if not (self.answer_token or "").strip():
                raise SystemExit(
                    "Refusing to boot API outside local profile: QUARRY_ANSWER_TOKEN must be set "
                    "(required for /answer)."
                )


@lru_cache
def settings() -> Settings:
    return Settings()
