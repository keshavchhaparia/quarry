"""Index-time enrichment: parent-child and contextual retrieval.

Both are index-time, so the caller never pays for them. Both were UNPROVEN on our data
as of this writing — the ablation that should have settled them hit a ceiling (the
baseline already scored 0.98 R@1200w, leaving nothing to recover). They are implemented
and off by default until a harder golden set says otherwise.
"""
from __future__ import annotations

import json
import os

from ..adapters.base import CHUNKERS, ParsedDoc, RawChunk


def apply_parent_child(
    doc: ParsedDoc,
    chunker_name: str,
    chunker_params: dict,
    child_tokens: int,
    parent_multiple: int = 3,
    strategy: str = "section",
) -> list[RawChunk]:
    """Chunk at CHILD size, then group children into parents.

    Two strategies, because the obvious one turned out to be wrong:

      "section" (default) — group children by the SECTION they belong to. This is what
          parent-child is actually supposed to do: return the coherent enclosing section.
      "merge" — group consecutive children by accumulated word count. Kept only so the
          two can be compared; see below for why it is not the default.

    **Why "merge" is not the default.** It was, and it produced a sliding window rather
    than a section. Measured on a live payment-terminal manual index: **7 of 8 parents spanned more
    than one section, averaging 5.4 sections each**. A child headed `CONTACTLESS - SALE`
    returned a 452-word parent headed `CHIP & PIN TRANSACTIONS - REFUND`.

    That is strictly worse than simply raising k. Raising k returns the next most
    RELEVANT chunks; a merge-parent returns the physically ADJACENT ones, and adjacency
    is a much weaker signal than relevance. It measured exactly that way: at matched
    context volume the plain baseline at k=8 beat merge-parents at k=3, 0.9064 to 0.8801.

    The history is worth keeping. The first implementation re-ran the chunker with a
    tripled max_tokens, which does nothing to a structure-bound chunker and produced 61
    parents for 62 children — a degenerate 1:1 mapping. Merging fixed the RATIO (18.7:1),
    we saw a healthy-looking number and stopped. The ratio was the wrong health metric;
    "does a parent correspond to a section" was the right one, and it went unmeasured for
    weeks. Both strategies now report `section_spans` in meta so it cannot hide again.

    The obvious implementation — run the chunker twice, once at child size and once at
    parent size — does not work for a structure-aware chunker. `docling_hybrid` cuts on
    the document's own section boundaries, so raising max_tokens changes nothing when the
    sections are already small. Measured on that manual: that approach produced
    61 parents for 62 children, a degenerate ~1:1 mapping in which a parent IS its child
    and parent-child does nothing at all.

    Merging consecutive children guarantees a real fan-out, works for ANY chunker whether
    it is size-bound or structure-bound, and keeps boundaries consistent by construction:
    a child always lies inside exactly one parent because the parent is literally made of
    its children.
    """
    chunker = CHUNKERS.create(chunker_name)
    children = chunker.chunk(doc, {**chunker_params, "max_tokens": child_tokens})
    if not children:
        return []

    target = child_tokens * max(parent_multiple, 2)
    if strategy == "section":
        groups = _group_by_section(children, cap_words=target * 2)
    else:
        groups = _group_by_size(children, target)

    out: list[RawChunk] = []
    parent_positions: list[int] = []
    for grp in groups:
        text = "\n\n".join(g.content for g in grp)
        parent_positions.append(len(out))
        out.append(RawChunk(
            content=text,
            heading=next((g.heading for g in grp if g.heading), None),
            ordinal=len(out),
            is_parent=True,
            token_count=len(text.split()),
            meta={"chunker": chunker_name, "role": "parent", "child_count": len(grp),
                  "strategy": strategy, "section_spans": _section_spans(grp)},
        ))

    for gi, grp in enumerate(groups):
        for ch in grp:
            ch.is_parent = False
            ch.parent_ordinal = parent_positions[gi]
            ch.ordinal = len(out)
            ch.meta = {**ch.meta, "role": "child"}
            out.append(ch)
    return out


def _group_by_size(children: list[RawChunk], target: int) -> list[list[RawChunk]]:
    """Consecutive children packed to a word budget. A sliding window, not a section."""
    groups: list[list[RawChunk]] = []
    cur: list[RawChunk] = []
    running = 0
    for ch in children:
        w = len(ch.content.split())
        if cur and running + w > target:
            groups.append(cur)
            cur, running = [], 0
        cur.append(ch)
        running += w
    if cur:
        groups.append(cur)
    return groups


def _group_by_section(children: list[RawChunk], cap_words: int) -> list[list[RawChunk]]:
    """One parent per section, using the heading breadcrumb each child already carries.

    `cap_words` stops a very long section becoming a single enormous parent — returning
    3,000 words to the model is its own failure, and the point of parent-child is a
    coherent unit, not a maximal one. An over-long section is split, and the pieces stay
    within that section rather than bleeding into the next.

    Children with no heading attach to the current group, so a preamble before the first
    heading is not orphaned into a parent of its own.
    """
    groups: list[list[RawChunk]] = []
    cur: list[RawChunk] = []
    cur_key: str | None = None
    running = 0
    for ch in children:
        key = (ch.heading or "").strip() or cur_key
        w = len(ch.content.split())
        starts_new = cur and key != cur_key
        too_big = cur and running + w > cap_words
        if starts_new or too_big:
            groups.append(cur)
            cur, running = [], 0
        cur.append(ch)
        running += w
        cur_key = key
    if cur:
        groups.append(cur)
    return groups


def _section_spans(group: list[RawChunk]) -> int:
    """How many distinct sections this parent covers. 1 is correct; >1 is a window.

    Recorded in meta on every parent so the failure that hid for weeks is one query away:
    `SELECT avg((meta->>'section_spans')::int) FROM chunks WHERE meta->>'role'='parent'`.
    """
    seen = {(c.heading or "").strip() for c in group if (c.heading or "").strip()}
    return max(len(seen), 1)


def apply_contextual(
    chunks: list[RawChunk],
    doc: ParsedDoc,
    model: str = "gpt-4.1-mini",
    batch: int = 8,
) -> list[str | None]:
    """Prepend one LLM-written sentence situating each chunk in its document.

    A chunk reading "It must be changed before any transactions can be processed" is
    useless alone — changed from what? The situating sentence makes it findable by someone
    asking about supervisor passwords. Only CHILDREN are contextualised; parents are never
    embedded, so a context sentence on one would do nothing.
    """
    from openai import OpenAI

    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    outline = "\n".join(l for l in doc.text.splitlines() if l.lstrip().startswith("#"))[:3000]

    out: list[str | None] = [None] * len(chunks)
    targets = [i for i, c in enumerate(chunks) if not c.is_parent]

    for i in range(0, len(targets), batch):
        idxs = targets[i:i + batch]
        listing = "\n\n".join(f"[{j}] {chunks[k].content[:1200]}" for j, k in enumerate(idxs))
        resp = client.chat.completions.create(
            model=model, temperature=0, response_format={"type": "json_object"},
            messages=[{"role": "user", "content":
                       f"Document outline:\n{outline}\n\nFor EACH numbered excerpt below, "
                       f"write ONE short sentence situating it in the wider document so it "
                       f"makes sense on its own when retrieved in isolation. Name the topic "
                       f"or section. Do NOT repeat its content.\n\n{listing}\n\n"
                       f'Return JSON: {{"ctx": ["sentence for 0", ...]}}'}])
        ctx = json.loads(resp.choices[0].message.content).get("ctx", [])
        for j, k in enumerate(idxs):
            out[k] = ctx[j] if j < len(ctx) else None
    return out
