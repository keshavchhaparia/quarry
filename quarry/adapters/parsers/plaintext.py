"""Cheap parsers for formats that need no heavy model."""
from __future__ import annotations

import re

from ..base import PARSERS, ParsedDoc


@PARSERS.register("plaintext")
class PlainTextParser:
    def supports(self, mime: str, filename: str) -> bool:
        return mime.startswith("text/plain") or filename.lower().endswith(".txt")

    def parse(self, data: bytes, filename: str, params: dict) -> ParsedDoc:
        return ParsedDoc(text=data.decode("utf-8", "replace"), meta={"parser": "plaintext"})


@PARSERS.register("markdown")
class MarkdownParser:
    def supports(self, mime: str, filename: str) -> bool:
        return filename.lower().endswith((".md", ".markdown"))

    def parse(self, data: bytes, filename: str, params: dict) -> ParsedDoc:
        return ParsedDoc(text=data.decode("utf-8", "replace"), meta={"parser": "markdown"})


@PARSERS.register("html_strip")
class HtmlParser:
    """Naive tag-stripper. Kept as a BASELINE and a fallback, not a recommendation —
    measured against Docling on real Wix pages it retained 38-62% less real text and
    left the site navigation menu in every chunk."""

    def supports(self, mime: str, filename: str) -> bool:
        return "html" in mime or filename.lower().endswith((".html", ".htm"))

    def parse(self, data: bytes, filename: str, params: dict) -> ParsedDoc:
        s = data.decode("utf-8", "replace")
        s = re.sub(r"(?is)<(script|style|noscript)[^>]*>.*?</\1>", " ", s)
        s = re.sub(r"(?s)<[^>]+>", " ", s)
        s = re.sub(r"&nbsp;|&[a-z]+;", " ", s)
        return ParsedDoc(text=re.sub(r"\s+", " ", s).strip(), meta={"parser": "html_strip"})
