"""Build the ablation corpora with Quarry's own parser and chunker.

  manual-a  a real 22-page payment-terminal user manual (PDF), parsed by DoclingParser
            (prod config: OCR auto), 171 human-written questions with answers.
  manual-b  a real payment-terminal support KB written as agent instructions (escalation
            rules, self-serve and payment flows), markdown, 41 human-written questions.
  ac        a fictional AC-support KB (15 markdown docs) from the Duet project, with
            voice-style test cases whose gold chunks were labelled by an LLM judge.
  manual-a-fig  manual-a parsed with the docling-figures parser (a vision model describes
            each figure); that parser was built on a research branch and is not in this
            repository, so this corpus can only be rebuilt with it.

The real manuals and their questions are private and not in this repository: point the
settings below at your own documents and question sets ({"id", "q", "a"} per line). The
synthetic corpora come from gen_synthetic.py.

Every corpus is chunked with RecursiveChunker(max_tokens=200) and the heading breadcrumb is
prepended for embedding, exactly as build_index() does. Output: corpora/<name>/chunks.json
and queries.json.

    PYTHONPATH=. uv run --env-file <your env file> python experiments/ablation/build_corpora.py
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

from quarry.adapters.base import ParsedDoc
from quarry.adapters.chunkers.simple import RecursiveChunker
from quarry.adapters.parsers.docling_parser import DoclingParser

HERE = Path(__file__).parent
CORPORA = HERE / "corpora"
REPO = HERE.parent.parent
DATA = Path(os.environ.get("QUARRY_EXP_DATA", HERE / "data"))
MANUAL_A_PDF = DATA / "manual-a.pdf"
MANUAL_A_QUESTIONS = DATA / "manual-a.jsonl"
MANUAL_B_DOCS = DATA / "manual-b"            # one markdown file per document
MANUAL_B_QUESTIONS = DATA / "manual-b.jsonl"
DUET = Path(os.environ.get("DUET_REPO", REPO.parent / "duet"))  # for the ac corpus
CHUNK_TOKENS = 200
WORD = re.compile(r"[a-z0-9]+")


def chunk(text: str, source: str) -> list[dict]:
    out = []
    for rc in RecursiveChunker().chunk(ParsedDoc(text=text), {"max_tokens": CHUNK_TOKENS}):
        embed_text = f"{rc.heading.strip()}\n\n{rc.content}" if rc.heading else rc.content
        out.append({"id": f"{source}#{len(out)}", "source": source, "heading": rc.heading,
                    "content": rc.content, "text": embed_text})
    return out


def build_manual_a():
    d = CORPORA / "manual-a"
    d.mkdir(parents=True, exist_ok=True)
    cache = d / "parsed.md"
    if not cache.exists():
        parsed = DoclingParser().parse(MANUAL_A_PDF.read_bytes(), "manual-a.pdf", {"ocr": "auto"})
        cache.write_text(parsed.text)
    chunks = chunk(cache.read_text(), "manual-a.pdf")
    queries = [{"id": r["id"], "query": r["q"], "answer": r["a"]}
               for r in map(json.loads, MANUAL_A_QUESTIONS.open())]
    _write(d, chunks, queries)


def _words(text: str) -> set[str]:
    return set(WORD.findall(text.lower()))


def build_ac():
    """Map the judge's gold (Duet chunk ids) onto Quarry's chunks by word containment."""
    sys.path.insert(0, str(DUET))
    from duet.knowledge.chunking import chunk_markdown

    d = CORPORA / "ac"
    d.mkdir(parents=True, exist_ok=True)
    kb = DUET / "profiles/ac_support/kb"
    chunks, duet_chunks = [], {}
    for doc in sorted(kb.glob("*.md")):
        chunks += chunk(doc.read_text(), doc.name)
        duet_chunks.update({c.chunk_id: c for c in chunk_markdown(doc.name, doc.read_text(), 200)})
    cases = json.loads((DUET / "experiments/retrieval/data/ac/labelled.json").read_text())
    queries = []
    for c in cases:
        if not (c["need_kb"] and c["gen_need_kb"] and c["split"] == "test" and c["reference"]):
            continue
        gold = set()
        for gid in c["gold"]:
            gw = _words(duet_chunks[gid].content if hasattr(duet_chunks[gid], "content") else duet_chunks[gid].text)
            for qc in chunks:
                if qc["source"] != gid.split("#")[0]:
                    continue
                qw = _words(qc["content"])
                if qw and len(qw & gw) / min(len(qw), len(gw)) >= 0.6:
                    gold.add(qc["id"])
        if gold:
            queries.append({"id": c["id"], "query": c["reference"], "gold": sorted(gold),
                            "shape": c["shape"], "messages": c["messages"]})
    _write(d, chunks, queries)


def build_manual_a_figures():
    """Same PDF and questions, parsed by `docling-figures`: diagrams become searchable text."""
    from quarry.adapters.parsers.docling_figures import DoclingFiguresParser

    d = CORPORA / "manual-a-fig"
    (d / "figures").mkdir(parents=True, exist_ok=True)
    cache = d / "parsed.md"
    if not cache.exists():
        parsed = DoclingFiguresParser().parse(MANUAL_A_PDF.read_bytes(), "manual-a.pdf", {"ocr": "auto"})
        cache.write_text(parsed.text)
        (d / "figures.json").write_text(json.dumps(parsed.meta.get("figures", []), indent=1))
        for name, data in parsed.assets.items():
            (d / "figures" / name).write_bytes(data)
    chunks = chunk(cache.read_text(), "manual-a.pdf")
    queries = json.loads((CORPORA / "manual-a" / "queries.json").read_text())
    _write(d, chunks, queries)


def build_manual_a_figures_zero():
    """manual-a-fig's parse, chunked with figure descriptions counted as zero words (the
    current chunkers), so its boundaries match plain manual-a. Ids carry their own source
    name: the judge cache is keyed by chunk id, and manual-a-fig reuses plain's ids."""
    text = (CORPORA / "manual-a-fig" / "parsed.md").read_text()
    chunks = chunk(text, "manual-a-figz.pdf")
    queries = json.loads((CORPORA / "manual-a" / "queries.json").read_text())
    _write(CORPORA / "manual-a-figz", chunks, queries)


def build_manual_b():
    """Agent-instruction KB (escalation rules, self-serve and payment flows), 41 human Q/A."""
    d = CORPORA / "manual-b"
    d.mkdir(parents=True, exist_ok=True)
    chunks = []
    for doc in sorted(MANUAL_B_DOCS.glob("*.md")):
        chunks += chunk(doc.read_text(), doc.stem)
    queries = [{"id": r["id"], "query": r["q"], "answer": r["a"]}
               for r in map(json.loads, MANUAL_B_QUESTIONS.open())]
    _write(d, chunks, queries)


def _write(d: Path, chunks, queries):
    (d / "chunks.json").write_text(json.dumps(chunks, indent=1))
    (d / "queries.json").write_text(json.dumps(queries, indent=1))
    print(f"{d.name}: {len(chunks)} chunks, {len(queries)} queries")


if __name__ == "__main__":
    if sys.argv[1:] == ["manual-a-figz"]:
        build_manual_a_figures_zero()
        sys.exit(0)
    build_ac()
    build_manual_a()
    build_manual_b()
    build_manual_a_figures()
