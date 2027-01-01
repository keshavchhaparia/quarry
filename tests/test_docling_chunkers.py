"""Docling's chunkers write tables as Markdown, which the answering model and ingest/table_rows.py read."""
from __future__ import annotations

import json
import sys

import pytest

from quarry.adapters import chunkers  # noqa: F401  (registers them)
from quarry.adapters.base import CHUNKERS, ParsedDoc
from quarry.ingest.table_rows import row_texts

pytest.importorskip("docling_core")
ROWS = [(f"Expense number {n}", str(1000 + n), str(2000 + n)) for n in range(30)]


@pytest.fixture
def report(monkeypatch):
    for name in [n for n, module in sys.modules.items() if getattr(module, "__spec__", True) is None]:
        if name.partition(".")[0] in ("torch", "docling", "sentence_transformers"):
            monkeypatch.delitem(sys.modules, name)                  # conftest's stand-ins: Docling needs the real ones
    from docling_core.types.doc import DoclingDocument, DocItemLabel, TableCell, TableData
    table = [("", "2019", "2018"), *ROWS]
    cells = [TableCell(text=text, start_row_offset_idx=r, end_row_offset_idx=r + 1, start_col_offset_idx=c,
                       end_col_offset_idx=c + 1, column_header=r == 0, row_header=c == 0 and r > 0)
             for r, row in enumerate(table) for c, text in enumerate(row)]
    doc = DoclingDocument(name="report")
    doc.add_heading("Costs")
    doc.add_text(label=DocItemLabel.TEXT, text="Our costs were as follows.")
    doc.add_table(data=TableData(num_rows=len(table), num_cols=3, table_cells=cells))
    return ParsedDoc(text="", native=json.loads(doc.model_dump_json()), native_kind="docling_json")


@pytest.mark.parametrize("name", ["docling_hybrid", "docling_hierarchical"])
def test_a_table_stays_readable(report, name):
    chunks = CHUNKERS.create(name).chunk(report, {"max_tokens": 160})
    lines = [line for c in chunks for line in c.content.splitlines()]
    for row in ROWS:                                                # whole rows, each of them once
        assert lines.count("| " + " | ".join(row) + " |") == 1
    with_table = [c for c in chunks if "| Expense" in c.content]
    assert all("|  | 2019 | 2018 |" in c.content for c in with_table)           # with their headings
    assert all(c.heading == "Costs" for c in with_table)
    assert sum(len(row_texts(c.content)) for c in chunks) == len(ROWS)


def test_a_long_table_is_cut_to_size(report):
    chunks = CHUNKERS.create("docling_hybrid").chunk(report, {"max_tokens": 160})
    assert len(chunks) > 2
