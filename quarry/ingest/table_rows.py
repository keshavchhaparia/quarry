"""The rows of a table, as short texts that get a vector of their own.

One vector for a whole table says what the table is about, not which rows it has, so "What was total
long-term debt?" finds prose about debt before the table with that row. Each row is therefore embedded
too, as its name and the column headings, and a chunk is ranked by whichever of its vectors is nearest
to the question. Numbers and the text around the table are left out: with them in, rows of one table
all look alike. Measurements are in experiments/benchmark/PROTOCOL.md, fifth round.

Tables arrive in two forms: Markdown, and the "row, column = value." sentences Docling's chunkers write.
"""
from __future__ import annotations

import re

_LINE = re.compile(r"^\s*\|(.*)\|\s*$")
_RULE = re.compile(r"^[\s:|-]+$")
_CELL_BORDER = re.compile(r"(?<!\\)\|")
_MIN_SENTENCES = 3                  # on one line; fewer is more likely code ("a, b = c") than a table
_AMOUNT = re.compile(r"^[\s$€£¥()\-+%.,\d*—–]*$")
# "Replacing the battery ........ 22": a table of contents. Its rows are the names of sections found
# elsewhere, so they would win every question from the section that has the answer.
_LEADER = re.compile(r"\.{5,}")
_YEAR = re.compile(r"^(19|20)\d\d$")


def row_texts(content: str) -> list[str]:
    """One text per table row in a chunk; empty when it holds no table."""
    found = [text for table in _markdown_tables(content) for text in _from_cells(table)]
    return list(dict.fromkeys(found or _from_sentences(content)))


def _markdown_tables(content: str) -> list[list[list[str]]]:
    tables, lines = [], []
    for line in [*content.splitlines(), ""]:
        row = _LINE.match(line)
        if row:
            lines.append(row[1])
        else:
            if len(lines) > 2 and _RULE.match(lines[1]) and not _LEADER.search("".join(lines)):
                tables.append([[c.strip() for c in _CELL_BORDER.split(x)] for x in [lines[0], *lines[2:]]])
            lines = []
    return tables


def _from_cells(rows: list[list[str]]) -> list[str]:
    # Headings can take several lines; the later ones have nothing in the first column.
    first = next((n for n, row in enumerate(rows) if n and row[0]), len(rows))
    headings = " ".join(_words(cell for row in rows[:first] for cell in row))
    out, section = [], ""
    for name, *values in rows[first:]:
        if name and not any(values):        # a line such as "Current assets:" above its rows
            section = name
        elif name:
            out.append(_text([section, name, *(v for v in values if not _AMOUNT.match(v))], headings))
    return out


def _from_sentences(content: str) -> list[str]:
    columns: dict[str, list[str]] = {}
    for line in content.splitlines():
        # "row, column = value. row, column = value." cut at " = ": each piece but the last ends in a
        # row and a column, and each but the first starts with the value before them.
        first, *rest = line.split(" = ")
        cells = [first, *(piece.partition(". ")[2] for piece in rest[:-1])]
        if len(rest) < _MIN_SENTENCES or _LEADER.search(line) or not all(", " in cell for cell in cells):
            continue
        for cell in cells:
            row, _, column = cell.rpartition(", ")
            if row.strip():
                columns.setdefault(row.strip(), []).append(column.strip())
    return [_text([row], " ".join(_words(names))) for row, names in columns.items()]


def _words(cells) -> list[str]:
    return [c for c in cells if c and (_YEAR.match(c) or not _AMOUNT.match(c))]


def _text(row: list[str], headings: str) -> str:
    return "\n".join(filter(None, (" ".join(filter(None, row)), headings)))
