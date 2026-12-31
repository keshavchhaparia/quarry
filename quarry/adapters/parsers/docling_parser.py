"""Docling: layout-aware parsing for PDF / DOCX / PPTX / HTML / scans.

Two things measured on real customer data drive the defaults here:

1. OCR is OFF unless a page yields no extractable text. On a text-layer PDF, OCR
   produced BYTE-IDENTICAL output at 16.6s versus 7.4s without it — pure waste.
2. Docling strips navigation boilerplate that naive tag-stripping leaves behind. On a
   real Wix site it extracted 44-62% more genuine text and removed the nav menu that was
   byte-identical across all eight pages (which would otherwise fill the index with
   near-duplicate junk competing against real content).
"""
from __future__ import annotations

import json
import logging
import re
import tempfile
from pathlib import Path

from ...config import settings
from ...ingest.figures import marker, to_png
from ..base import PARSERS, ParsedDoc

log = logging.getLogger("quarry.parser.docling")

_EXT = {
    "application/pdf": ".pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx",
    "application/vnd.openxmlformats-officedocument.presentationml.presentation": ".pptx",
    "text/html": ".html",
    "text/markdown": ".md",
}


@PARSERS.register("docling")
class DoclingParser:
    """params: {"ocr": "auto" | "always" | "never"}"""

    # Formats Docling reads. Split by cost, because the difference is large and not obvious:
    #
    #   LAYOUT  — no structure in the file, so a vision model has to recover it from the
    #             page image. Hundreds of ms to seconds per page.
    #   NATIVE  — structure is already explicit in the file (OOXML parts, CSV rows), so
    #             Docling reads it directly and never loads the vision models at all.
    #             Measured: pricing.xlsx 4.6 ms, pricing.csv 0.8 ms.
    #
    # Spreadsheets sat outside both lists until 2026-09-22, which meant pick_parser fell
    # through to `plaintext` and decoded a ZIP archive as UTF-8 — a KB silently poisoned
    # with 'PK\x03\x04...' mojibake, with no error raised anywhere. See _assert_sane().
    LAYOUT_EXT = (".pdf", ".png", ".jpg", ".jpeg", ".tiff", ".tif", ".bmp", ".webp")
    NATIVE_EXT = (".docx", ".doc", ".pptx", ".ppt", ".xlsx", ".xls", ".csv",
                  ".odt", ".ods", ".odp", ".rtf", ".html", ".htm", ".md", ".adoc", ".epub")

    def supports(self, mime: str, filename: str) -> bool:
        return filename.lower().endswith(self.LAYOUT_EXT + self.NATIVE_EXT)

    def _converter(self, ocr: bool):
        from docling.document_converter import DocumentConverter, PdfFormatOption
        from docling.datamodel.base_models import InputFormat
        from docling.datamodel.pipeline_options import PdfPipelineOptions

        opts = PdfPipelineOptions()
        opts.do_ocr = ocr
        opts.do_table_structure = True
        opts.generate_picture_images = True
        opts.images_scale = settings().figure_scale
        return DocumentConverter(
            format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})

    def parse(self, data: bytes, filename: str, params: dict) -> ParsedDoc:
        mode = (params or {}).get("ocr", "auto")
        suffix = Path(filename).suffix or _EXT.get(params.get("mime", ""), ".bin")

        with tempfile.NamedTemporaryFile(suffix=suffix, delete=True) as tmp:
            tmp.write(data)
            tmp.flush()

            doc = self._converter(ocr=(mode == "always")).convert(tmp.name).document
            ocr_used = mode == "always"

            # OCR is only ever relevant to LAYOUT formats. A spreadsheet or a .docx
            # carries its text explicitly; running OCR on one is pure waste, and
            # _empty_pages has no page provenance to reason about there anyway (it
            # reported "1/1 pages have no text layer" for a perfectly-parsed .xlsx).
            is_layout = filename.lower().endswith(self.LAYOUT_EXT)

            if mode == "auto" and is_layout:
                empty, total = _empty_pages(doc)
                frac = empty / max(total, 1)
                # Decide on PER-PAGE evidence, not on the whole document's length.
                #
                # The old test was `len(text) < 50` over the entire document, so a
                # 100-page PDF whose first 99 pages are scans and whose last page is a
                # digital appendix cleared 50 characters easily — OCR never fired and 99
                # pages were dropped in silence.
                #
                # But "any empty page" over-fires in the other direction: our payment-terminal
                # manual has 4/22 pages that are diagram-only, and OCR'ing them cost
                # 66 extra seconds to recover 286 characters. An image-only page is not
                # the same thing as a scanned page.
                #
                # So: trigger on the FRACTION of empty pages. A genuinely scanned or
                # mixed-mode document has most of its pages empty; a manual with some
                # full-page diagrams has a few. Docling gives us no cheap way to OCR
                # just the empty pages, so this stays a document-level decision made on
                # per-page evidence.
                threshold = float((params or {}).get("ocr_page_threshold", 0.2))
                if empty and (frac > threshold or total == empty):
                    log.info("docling: %d/%d pages (%.0f%%) have no text layer -> OCR pass",
                             empty, total, 100 * frac)
                    doc = self._converter(ocr=True).convert(tmp.name).document
                    ocr_used = True
                elif empty:
                    log.info("docling: %d/%d pages have no text layer, below the %.0f%% "
                             "threshold — treating them as image-only, no OCR",
                             empty, total, 100 * threshold)

            figures, described = _take_figures(doc)
            text = doc.export_to_markdown()
            text = _inline_captions(doc, text)

        meta = {"parser": "docling", "ocr_mode": mode, "ocr_used": ocr_used,
                "chars": len(text), "figures": described}
        meta.update(_assert_sane(text, filename))

        return ParsedDoc(
            text=text,
            native=json.loads(doc.model_dump_json()),
            native_kind="docling_json",
            meta=meta,
            figures=figures,
        )


# ------------------------------------------------------------------ helpers
def _empty_pages(doc) -> tuple[int, int]:
    """(pages with no extractable text, total pages).

    Text is attributed to a page through each item's provenance, so a page that holds
    only a scanned image contributes nothing and shows up here. Pictures and tables are
    ignored deliberately — a page containing only a diagram is not a page that needs OCR.
    """
    try:
        pages = set(doc.pages.keys()) if hasattr(doc, "pages") else set()
        total = len(pages) or 1
    except Exception:                                          # noqa: BLE001
        return 0, 1

    chars: dict[int, int] = {p: 0 for p in pages}
    try:
        for item, _ in doc.iterate_items():
            txt = (getattr(item, "text", "") or "").strip()
            if not txt:
                continue
            for prov in (getattr(item, "prov", None) or []):
                pno = getattr(prov, "page_no", None)
                if pno is not None:
                    chars[pno] = chars.get(pno, 0) + len(txt)
    except Exception:                                          # noqa: BLE001
        return 0, total

    # 20 chars is well below a real page of prose but above a stray page number.
    return sum(1 for n in chars.values() if n < 20), total


def _take_figures(doc) -> tuple[dict[int, bytes], list[dict]]:
    """Move the images out of the document, leaving a marker after each (quarry/ingest/figures.py).

    The marker is a text item, so it reaches the markdown and Docling's own chunkers alike."""
    from docling_core.types.doc import DocItemLabel
    cfg = settings()
    figures, described = {}, []
    for n, picture in enumerate(doc.pictures):
        image = picture.get_image(doc)
        picture.image = None                    # or every image is stored again inside the parse
        png = image and to_png(image, cfg.figure_min_px, cfg.figure_max_px)
        if not png:
            continue
        figures[n], width, height = png
        caption = picture.caption_text(doc).strip()
        described.append({"n": n, "page": picture.prov[0].page_no if picture.prov else None,
                          "width": width, "height": height, "caption": caption,
                          "text": _printed_text(doc, picture, skip=caption)[:cfg.figure_max_text]})
        doc.insert_text(sibling=picture, label=DocItemLabel.TEXT, text=marker(n), after=True)
    return figures, described


def _printed_text(doc, picture, skip: str) -> str:
    """The labels printed in an image. Docling reads them but its exports leave them out."""
    items = (child.resolve(doc) for child in picture.children)
    labels = (getattr(item, "text", "").strip() for item in items)
    return ", ".join(dict.fromkeys(label for label in labels if label and label != skip))


_IMG_PLACEHOLDER = "<!-- image -->"


def _inline_captions(doc, text: str) -> str:
    """Replace Docling's bare `<!-- image -->` markers with the figure's caption.

    A picture contributes NOTHING to a text index — the markdown placeholder is literally
    an empty comment. Where Docling detected a caption, that caption is the only textual
    handle on the figure, so putting it in the text stream makes the figure findable.

    Measured on a payment-terminal manual: 76 pictures, of which **3** carry a caption
    ('Paper feed (long press)', 'USB micro AB', 'MicroSD Slot'). So this recovers three
    short labels, not a corpus. It is nearly free and strictly better than an empty
    comment, but it is NOT a solution to diagrams carrying meaning — that needs VLM
    captioning, which is a different and much larger decision.
    """
    caps: list[str] = []
    try:
        for pic in (getattr(doc, "pictures", None) or []):
            c = ""
            try:
                c = (pic.caption_text(doc) or "").strip()
            except Exception:                                  # noqa: BLE001
                c = ""
            caps.append(c)
    except Exception:                                          # noqa: BLE001
        return text

    if not caps or _IMG_PLACEHOLDER not in text:
        return text

    out, idx = [], 0
    for part in text.split(_IMG_PLACEHOLDER):
        out.append(part)
        if idx < len(caps):
            cap = caps[idx]
            out.append(f"Figure: {cap}" if cap else _IMG_PLACEHOLDER)
        idx += 1
    return "".join(out[:-1]) if out and out[-1] == "" else "".join(out)


_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


def _assert_sane(text: str, filename: str) -> dict:
    """Cheap output assertions, recorded in meta and logged when they trip.

    Every parsing bug found so far SUCCEEDED: the job finished, the index built, the API
    returned 200, and the only symptom was retrieval that was inexplicably bad on certain
    documents — which then gets misattributed to the chunker or the embedder, because
    those are the parts people look at.

    A binary file decoded as UTF-8 is unmistakable: replacement characters and control
    bytes. This does not raise, because a partially-readable document is still worth
    indexing; it records the evidence so a bad ingest is one query away from being found.
    """
    n = max(len(text), 1)
    repl = text.count("�")
    ctrl = len(_CTRL.findall(text))
    flags = {"repl_char_ratio": round(repl / n, 5), "ctrl_char_count": ctrl}

    if repl / n > 0.01 or ctrl > 20:
        flags["suspect_binary"] = True
        log.warning("parser output looks like binary, not text: %s "
                    "(replacement=%.2f%%, control=%d) — wrong parser for this format?",
                    filename, 100 * repl / n, ctrl)
    if len(text.strip()) < 20:
        flags["suspect_empty"] = True
        log.warning("parser produced almost no text for %s (%d chars)", filename, len(text))
    return flags
