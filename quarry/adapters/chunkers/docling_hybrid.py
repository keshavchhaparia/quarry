"""Docling's structure-aware chunkers. `docling_hybrid` is the measured default.

Benchmarked against five alternatives on a real KB with a 41-question golden set,
scored at a fixed CONTEXT BUDGET (not recall@k, which rewards large chunks for free):

    docling_hybrid  R@600w 0.85  R@1200w 0.98  straddle 0.00   <- best at both sizes
    semantic        R@600w 0.81  R@1200w 0.90  straddle 0.02
    recursive       R@600w 0.81  R@1200w 0.83  straddle 0.05
    sentence        R@600w 0.76  R@1200w 0.81  straddle 0.10

"Hybrid" here means structure-aware AND size-aware — nothing to do with hybrid search.
It cuts on the document's own heading/section tree, then splits oversized pieces and
merges undersized neighbours to a token cap. Cutting on structure is why it never split
an answer across a boundary (straddle 0.00) in 41 questions.
"""
from __future__ import annotations

from ..base import CHUNKERS, ParsedDoc, RawChunk


def _load_native(doc: ParsedDoc):
    if doc.native_kind != "docling_json" or doc.native is None:
        return None
    import json
    from docling_core.types.doc import DoclingDocument
    payload = doc.native if isinstance(doc.native, str) else json.dumps(doc.native)
    return DoclingDocument.model_validate_json(payload)


def _markdown_tables():
    """Docling's own text for chunks, with tables as compact Markdown.

    By default its chunkers write a table as "row, column = value." for every cell. That repeats the
    row and column names so often that a chunk holds about five rows, cuts tables in the middle of a
    row, and is hard to read for the model that answers. On report pages it cost 0.03 nDCG@10.
    """
    from docling_core.transforms.chunker.hierarchical_chunker import ChunkingDocSerializer, ChunkingSerializerProvider
    from docling_core.transforms.serializer.markdown import MarkdownTableSerializer

    class MarkdownTables(ChunkingSerializerProvider):
        def get_serializer(self, doc):
            serializer = ChunkingDocSerializer(doc=doc, table_serializer=MarkdownTableSerializer())
            serializer.params = serializer.params.model_copy(update={"compact_tables": True})
            return serializer

    return MarkdownTables()


def pack_to_target(chunks: list[RawChunk], target_words: int) -> list[RawChunk]:
    """Merge consecutive chunks up to a TARGET size, never splitting one.

    `max_tokens` on a structure-aware chunker is a CEILING, not a target. docling_hybrid
    cuts on the document's own section boundaries, so when those sections are small it
    never approaches the cap: measured on a payment-terminal manual with max_tokens=160, chunks
    came out at **23 words / 194 chars average**.

    Packing is NOT about making chunks big for its own sake — a bigger chunk dilutes the
    embedding and costs prefill. It is about reaching a size that can actually HOLD an
    answer. The right target is a property of the content and belongs in per-index config,
    which is why this is a parameter and not a constant.
    """
    if target_words <= 0 or not chunks:
        return chunks
    out: list[RawChunk] = []
    cur: list[RawChunk] = []
    n = 0
    for ch in chunks:
        w = len(ch.content.split())
        if cur and n + w > target_words:
            out.append(_merge(cur, len(out)))
            cur, n = [], 0
        cur.append(ch); n += w
    if cur:
        out.append(_merge(cur, len(out)))
    return out


def _merge(group: list[RawChunk], ordinal: int) -> RawChunk:
    text = "\n\n".join(g.content for g in group)
    return RawChunk(content=text,
                    heading=next((g.heading for g in group if g.heading), None),
                    ordinal=ordinal, token_count=len(text.split()),
                    meta={**group[0].meta, "merged_from": len(group)})


def _fallback(doc: ParsedDoc, max_tokens: int) -> list[RawChunk]:
    """Used when the document was parsed by something other than Docling."""
    from .simple import RecursiveChunker
    return RecursiveChunker().chunk(doc, {"max_tokens": max_tokens})


@CHUNKERS.register("docling_hybrid")
class DoclingHybridChunker:
    """params: {"max_tokens": 160}  — ~120 words, the measured sweet spot.

    Smaller chunks beat larger ones at every context budget we tested: more, sharper
    chunks fit the same prompt.
    """

    def chunk(self, doc: ParsedDoc, params: dict) -> list[RawChunk]:
        p = params or {}
        max_tokens = int(p.get("max_tokens", 160))
        # Pack by DEFAULT. Leaving this at 0 meant the packing function existed, was
        # documented, was tested — and did nothing unless a caller knew to opt in.
        # Measured on that manual at max_tokens=200 with packing off: median
        # **15 words**, mean 30, and 74 of 102 chunks under 30 words. A 15-word chunk
        # cannot hold an answer, so the whole index was fragments.
        #
        # ~0.75 words per token is the usual English ratio, so this fills toward the
        # ceiling the caller actually asked for instead of stopping far below it.
        # Pass target_words=0 explicitly to get raw structural sizes back.
        target_words = int(p.get("target_words", round(max_tokens * 0.75)))
        native = _load_native(doc)
        if native is None:
            return pack_to_target(_fallback(doc, max_tokens), target_words)

        from docling_core.transforms.chunker.hybrid_chunker import HybridChunker
        out: list[RawChunk] = []
        chunker = HybridChunker(max_tokens=max_tokens, serializer_provider=_markdown_tables())
        for i, c in enumerate(chunker.chunk(native)):
            heading = None
            headings = getattr(getattr(c, "meta", None), "headings", None)
            if headings:
                heading = " > ".join(str(h) for h in headings)
            text = c.text.strip()
            if not text:
                continue
            out.append(RawChunk(content=text, heading=heading, ordinal=len(out),
                                token_count=len(text.split()),
                                meta={"chunker": "docling_hybrid"}))
        return pack_to_target(out, target_words)


@CHUNKERS.register("docling_hierarchical")
class DoclingHierarchicalChunker:
    """Pure structural chunking, no token cap. Also scored straddle 0.00 but produced
    less uniform sizes, which cost it at tight context budgets."""

    def chunk(self, doc: ParsedDoc, params: dict) -> list[RawChunk]:
        p = params or {}
        max_tokens = int(p.get("max_tokens", 160))
        target_words = int(p.get("target_words", round(max_tokens * 0.75)))
        native = _load_native(doc)
        if native is None:
            return pack_to_target(_fallback(doc, max_tokens), target_words)

        from docling_core.transforms.chunker import HierarchicalChunker
        out: list[RawChunk] = []
        for c in HierarchicalChunker(serializer_provider=_markdown_tables()).chunk(native):
            text = c.text.strip()
            if not text:
                continue
            heading = None
            headings = getattr(getattr(c, "meta", None), "headings", None)
            if headings:
                heading = " > ".join(str(h) for h in headings)
            out.append(RawChunk(content=text, heading=heading, ordinal=len(out),
                                token_count=len(text.split()),
                                meta={"chunker": "docling_hierarchical"}))
        # This chunker has no token cap of its own, so without packing it emitted a
        # median of 16 words and 101 of 124 chunks under 30. Same failure as above.
        return pack_to_target(out, target_words)
