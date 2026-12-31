"""Images in a document, kept with the chunk they belong to.

A text index drops every image, so an agent could be told how to seat a card but never shown the
diagram beside that sentence. The parser saves each image and leaves a marker where it stood. The
marker goes through any chunker like a word, then becomes `meta.figures` on the chunk it ended up in.
In the text it gives way to the labels printed in the image, when the file holds them as text, as a
PDF's drawings do. No model looks at the image: it is found through its labels and the text around it.
"""
from __future__ import annotations

import io
import re

from ..adapters.base import RawChunk

MARKER = re.compile(r"\s*\u27e6figure:(\d+)\u27e7")


def marker(n: int) -> str:
    """No spaces, so no chunker can cut it. No markup, so no exporter escapes it."""
    return f"\u27e6figure:{n}\u27e7"


def to_png(image, min_side: int, max_side: int) -> tuple[bytes, int, int] | None:
    """(PNG, width, height), or None for an icon."""
    if min(image.size) < min_side:
        return None
    image = image.convert("RGBA" if "A" in image.getbands() else "RGB")      # a copy, and PNG has no CMYK
    image.thumbnail((max_side, max_side))
    out = io.BytesIO()
    image.save(out, format="PNG")
    return out.getvalue(), *image.size


def _labels(figure: dict | None) -> str:
    # Added here and not in the parsed text, so labels do not move the chunk boundaries.
    return f"\n[Image: {figure['text']}]" if figure and figure.get("text") else ""


def attach(chunks: list[RawChunk], figures: list[dict], document_id: str) -> None:
    """Turn the markers in each chunk into `meta.figures`, in place."""
    known = {figure["n"]: figure for figure in figures}
    for chunk in chunks:
        found = [int(n) for n in dict.fromkeys(MARKER.findall(chunk.content))]
        if not found:
            continue
        # A section holding only an unlabelled image is still findable, by its heading.
        chunk.content = MARKER.sub(lambda m: _labels(known.get(int(m[1]))), chunk.content).strip() or chunk.heading or "Image"
        chunk.meta["figures"] = [{**known[n], "url": f"/v1/documents/{document_id}/figures/{n}"}
                                 for n in found if n in known]
