"""Request/response models."""
from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field

from .config import settings
from .retrieval.query import DEFAULT_HYBRID_WEIGHT


class CollectionCreate(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    slug: str | None = None
    tenant_id: str = "default"
    meta: dict = Field(default_factory=dict)


class CollectionOut(BaseModel):
    id: str
    name: str
    slug: str
    tenant_id: str
    active_index_id: str | None
    document_count: int = 0
    index_count: int = 0
    created_at: datetime


class DocumentOut(BaseModel):
    id: str
    collection_id: str
    filename: str
    mime: str
    byte_size: int
    parse_status: str
    parser_name: str | None = None
    parsed_chars: int = 0
    parse_error: str | None = None
    job_id: str | None = None


class IndexConfig(BaseModel):
    """The whole adapter selection for one index. Everything here is data — which is
    what makes strategies swappable per knowledge base."""
    parser: dict = Field(default_factory=lambda: {"name": "docling", "params": {"ocr": "auto"}})
    chunker: dict = Field(
        default_factory=lambda: {"name": "docling_hybrid", "params": {"max_tokens": 160}})
    enrich: dict = Field(default_factory=lambda: {"parent_child": False, "contextual": False})
    # by_language: documents that are not in English get the multilingual model (ingest/language.py).
    # A request that names an embedder replaces all of this, so a named model is always the one used.
    embedder: dict = Field(default_factory=lambda: {"name": settings().default_embedder, "by_language": True})
    # hybrid_weight: how much keywords count (retrieval/query.py). The default held up on every
    # kind of data in experiments/benchmark; 0 turns keywords off.
    retrieval: dict = Field(
        default_factory=lambda: {"hybrid_weight": DEFAULT_HYBRID_WEIGHT, "k": 4,
                                 "candidates": 30, "expand_parents": True})


class IndexCreate(BaseModel):
    name: str | None = None
    config: IndexConfig = Field(default_factory=IndexConfig)
    activate_when_ready: bool = False


class IndexOut(BaseModel):
    id: str
    collection_id: str
    name: str | None
    config: dict
    embedder_name: str
    embedding_dim: int
    status: str
    chunk_count: int
    document_count: int
    build_seconds: float | None = None
    error: str | None = None
    is_active: bool = False
    job_id: str | None = None


class RetrieveRequest(BaseModel):
    kb_id: str | None = Field(None, description="Collection id; resolves to its active index")
    index_id: str | None = Field(None, description="Query a SPECIFIC index (A/B and evaluation)")
    query: str = Field(min_length=1)
    k: int | None = None
    hybrid_weight: float | None = None
    candidates: int | None = None
    expand_parents: bool | None = None
    # 1.0 = pure relevance (MMR off). Lower trades relevance for diversity, so the k
    # results cover different regions instead of crowding the best-matching one.
    # This was implemented in retrieval/query.py and unreachable from the API — the same
    # dead-config shape as parent_child, which sat behind a documented flag no chunker
    # ever honoured.
    mmr_lambda: float | None = Field(None, ge=0.0, le=1.0)
    metadata_filter: dict[str, Any] | None = None
    rerank: bool | None = Field(None, description="Reorder with the cross-encoder: more accurate, slower")
    correct_spelling: bool | None = Field(None, description="Correct typos to words the documents use. On by default")
    split_questions: bool | None = Field(None, description="Also search each question of a message that holds several. On by default")


class HitOut(BaseModel):
    chunk_id: int
    document_id: str
    content: str
    heading: str | None
    score: float
    vector_rank: int | None
    keyword_rank: int | None
    meta: dict
    similarity: float | None = None
    rerank_score: float | None = None


class RetrieveResponse(BaseModel):
    index_id: str
    hits: list[HitOut]
    corrected_query: str | None = Field(None, description="The question as searched, when typos were corrected")
    questions: list[str] | None = Field(None, description="The questions searched one by one, when the message held several. "
                                        "The hits then alternate between them, so they are not in order of score")
    timings_ms: dict[str, float]


class JobOut(BaseModel):
    id: str
    kind: str
    status: str
    attempts: int
    error: str | None = None
    created_at: datetime
    finished_at: datetime | None = None
