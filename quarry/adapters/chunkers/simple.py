"""Chunkers that need no document structure. Baselines, and the path for plain text."""
from __future__ import annotations

import re

from ..base import CHUNKERS, ParsedDoc, RawChunk


_HEAD_RE = re.compile(r"^\s{0,3}(#{1,4})\s+(.+?)\s*$", re.MULTILINE)


def _heading_for(piece: str, running: dict) -> str | None:
    """Section breadcrumb for a chunk, labelled by where the chunk BEGINS.

    Mirrors what the incumbent does — every chunk carries its section path, so a chunk of
    bare table rows still states what it is. Without it a temperature table embeds as
    anonymous numbers and no embedder can rank it for a temperature question.

    Label by the FIRST heading in the piece (or the path carried in from earlier pieces
    when it has none). Using the last heading instead labels a chunk by where it ENDS,
    which mislabels every chunk that spans a section boundary — observed live: a chunk
    opening with "Quick Start Guide / GETTING STARTED" came out tagged SUPERVISOR
    PASSWORD purely because that heading appeared near its end.
    """
    matches = list(_HEAD_RE.finditer(piece))
    label_state = dict(running)
    if matches:
        first = matches[0]
        lvl = len(first.group(1))
        label_state[lvl] = first.group(2).strip()
        for deeper in [k for k in label_state if k > lvl]:
            label_state.pop(deeper, None)
    # advance the carried state through EVERY heading, so the next piece starts correctly
    for m in matches:
        lvl = len(m.group(1))
        running[lvl] = m.group(2).strip()
        for deeper in [k for k in running if k > lvl]:
            running.pop(deeper, None)
    if not label_state:
        return None
    return " > ".join(label_state[k] for k in sorted(label_state))


_ROW_RE = re.compile(r"^\s*\|.*\|\s*$")
_SEP_RE = re.compile(r"^\s*\|[\s:|-]+\|\s*$")


def _table_header(piece: str) -> tuple[str, str] | None:
    """The (header, separator) lines of the last markdown table opened in this piece."""
    lines = piece.splitlines()
    found = None
    for i in range(1, len(lines)):
        if _SEP_RE.match(lines[i]) and _ROW_RE.match(lines[i - 1]):
            found = (lines[i - 1].strip(), lines[i].strip())
    return found


def _starts_mid_table(piece: str) -> bool:
    """True when a piece opens with table rows that have no header of their own."""
    for line in piece.splitlines():
        if not line.strip():
            continue
        if _SEP_RE.match(line):          # its own header — nothing to repair
            return False
        return bool(_ROW_RE.match(line))
    return False


def _emit(pieces: list[str], name: str) -> list[RawChunk]:
    out: list[RawChunk] = []
    running: dict = {}
    carry_header: tuple[str, str] | None = None

    for piece in pieces:
        if not piece.strip():
            continue
        heading = _heading_for(piece, running)
        body = piece.strip()

        # Re-emit the header row when a table was split across chunks.
        #
        # A table bigger than max_tokens gets cut, and the second half arrives as bare
        # rows: `| 16 hours | 0-45 C |` with no idea which column is which. The value
        # survives and its MEANING does not, which is the worst possible outcome for a
        # corpus whose tables hold exactly the exact values embeddings are already bad at.
        #
        # The heading breadcrumb tells the chunk it is about "Battery"; only the header
        # row tells it that 16 hours is a DURATION and not a temperature.
        if carry_header and _starts_mid_table(body):
            body = f"{carry_header[0]}\n{carry_header[1]}\n{body}"

        hdr = _table_header(piece)
        if hdr:
            carry_header = hdr
        elif not _starts_mid_table(piece):
            carry_header = None          # left the table entirely

        out.append(RawChunk(content=body, heading=heading, ordinal=len(out),
                            token_count=len(body.split()), meta={"chunker": name}))
    return out


@CHUNKERS.register("fixed")
class FixedTokenChunker:
    """params: {"max_tokens": 160, "overlap": 20}. The naive baseline — it splits answers
    across boundaries 7% of the time in our benchmark."""

    def chunk(self, doc: ParsedDoc, params: dict) -> list[RawChunk]:
        p = params or {}
        size, overlap = int(p.get("max_tokens", 160)), int(p.get("overlap", 20))
        words, out, i = doc.text.split(), [], 0
        while i < len(words):
            out.append(" ".join(words[i:i + size]))
            i += max(1, size - overlap)
        return _emit(out, "fixed")


@CHUNKERS.register("recursive")
class RecursiveChunker:
    """Splits on progressively finer separators, then packs back up to the target.

    NOTE: Chonkie's own RecursiveChunker treats chunk_size as a CEILING and does not
    merge small pieces up, so it emits fragments like a bare heading with no body. We
    pack to a target instead, which is what the benchmark actually measured.
    """
    SEPS = ["\n## ", "\n### ", "\n\n", "\n", ". "]

    def chunk(self, doc: ParsedDoc, params: dict) -> list[RawChunk]:
        target = int((params or {}).get("max_tokens", 160))
        pieces = [doc.text]
        for sep in self.SEPS:
            nxt: list[str] = []
            for piece in pieces:
                if len(piece.split()) <= target:
                    nxt.append(piece)
                else:
                    parts = piece.split(sep)
                    nxt.extend(parts[0:1] + [sep.lstrip("\n") + x for x in parts[1:]])
            pieces = nxt
        out, cur, n = [], [], 0
        for piece in pieces:
            w = len(piece.split())
            if n + w > target and cur:
                out.append("\n".join(cur)); cur, n = [], 0
            cur.append(piece); n += w
        if cur:
            out.append("\n".join(cur))
        return _emit(out, "recursive")


@CHUNKERS.register("sentence")
class SentenceChunker:
    """Packs whole sentences to a target. Worst straddle rate measured (0.10) because
    sentence boundaries do not respect where an answer begins and ends."""

    def chunk(self, doc: ParsedDoc, params: dict) -> list[RawChunk]:
        target = int((params or {}).get("max_tokens", 160))
        sents = re.split(r"(?<=[.!?])\s+", doc.text)
        out, cur, n = [], [], 0
        for s in sents:
            w = len(s.split())
            if n + w > target and cur:
                out.append(" ".join(cur)); cur, n = [], 0
            cur.append(s); n += w
        if cur:
            out.append(" ".join(cur))
        return _emit(out, "sentence")
