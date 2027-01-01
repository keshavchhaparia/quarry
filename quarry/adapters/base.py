"""Adapter contracts and the registry.

Three independent registries — parsers, chunkers, embedders. Each maps a NAME to an
implementation, and an index's config selects by name. Adding a strategy is a new class
plus a decorator; the pipeline never changes.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Protocol, TypeVar

import numpy as np


# --------------------------------------------------------------------------- types
@dataclass
class ParsedDoc:
    """Parser output. `text` is the canonical linearised form (markdown where the parser
    can produce it). `native` carries the parser's richer representation when it has one —
    Docling's DoclingDocument, for instance — so structure-aware chunkers can use it."""
    text: str
    native: Any | None = None
    native_kind: str | None = None          # e.g. "docling_json"
    meta: dict = field(default_factory=dict)
    figures: dict[int, bytes] = field(default_factory=dict)     # PNGs by number; described in meta["figures"]


@dataclass
class RawChunk:
    """Chunker output, before embedding.

    Parent-child: a PARENT is stored but never embedded — it exists only to be returned
    in place of the child that matched. A CHILD carries `parent_ordinal` (an index into
    the same emitted list), which the pipeline resolves to a real `parent_id` once rows
    have ids. Small children match precisely; large parents give the LLM enough context.
    """
    content: str
    heading: str | None = None
    ordinal: int = 0
    parent_ordinal: int | None = None       # resolved to a real parent_id on insert
    is_parent: bool = False                 # parents are stored, NOT embedded
    token_count: int = 0
    meta: dict = field(default_factory=dict)


# ----------------------------------------------------------------------- protocols
class Parser(Protocol):
    name: str
    def supports(self, mime: str, filename: str) -> bool: ...
    def parse(self, data: bytes, filename: str, params: dict) -> ParsedDoc: ...


class Chunker(Protocol):
    name: str
    def chunk(self, doc: ParsedDoc, params: dict) -> list[RawChunk]: ...


class Embedder(Protocol):
    name: str
    dim: int
    def encode(self, texts: list[str], is_query: bool = False) -> np.ndarray: ...
    def warm(self) -> None: ...


# ------------------------------------------------------------------------ registry
T = TypeVar("T")


class Registry(dict):
    """Name -> factory. Instances are cached because loading an embedding model is
    expensive and must not happen per request."""

    def __init__(self, kind: str):
        super().__init__()
        self.kind = kind
        self._instances: dict[tuple, Any] = {}

    def register(self, name: str) -> Callable[[type[T]], type[T]]:
        def deco(cls: type[T]) -> type[T]:
            if name in self:
                raise ValueError(f"{self.kind} '{name}' already registered")
            self[name] = cls
            cls.name = name          # type: ignore[attr-defined]
            return cls
        return deco

    def create(self, name: str, **kwargs):
        if name not in self:
            raise KeyError(
                f"unknown {self.kind} '{name}'. registered: {sorted(self)}")
        key = (name, tuple(sorted(kwargs.items())))
        if key not in self._instances:
            self._instances[key] = self[name](**kwargs)
        return self._instances[key]

    def names(self) -> list[str]:
        return sorted(self)


PARSERS: Registry = Registry("parser")
CHUNKERS: Registry = Registry("chunker")
EMBEDDERS: Registry = Registry("embedder")

# Qwen3 wants its task spelled out before questions, and only before questions. Without it, searching
# a product manual by meaning alone scored 0.62 nDCG@10 instead of 0.82.
QWEN3_QUERY_PREFIX = ("Instruct: Given a web search query, retrieve relevant passages that answer the query\n"
                      "Query:")
