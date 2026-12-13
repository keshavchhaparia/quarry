"""Verify the parsing stage end to end, on generated fixtures, with real assertions.

Every parsing bug found so far SUCCEEDED — the job finished, the index built, the API
returned 200, and the damage only showed up much later as retrieval that was
inexplicably bad on certain documents. A try/except proves nothing here. What proves
something is asserting on the OUTPUT: did the right parser run, is the text actually
text, did the content survive, did OCR fire exactly when it should have.

Fixtures are generated rather than committed so this runs anywhere, and so each one
isolates a single documented failure:

    pricing.xlsx   a ZIP archive that used to be decoded as UTF-8 and stored as mojibake
    pricing.csv    rows that must keep their header attached
    digital.pdf    a real text layer — OCR must NOT fire
    scanned.pdf    no text layer at all — OCR MUST fire
    mixed.pdf      1 digital + 3 scanned pages — the case the old heuristic silently dropped
    wide_table.md  a table larger than max_tokens, which used to lose its header row

Run:  PYTHONPATH=. python scripts/verify-parsers.py
"""
from __future__ import annotations

import io
import pathlib
import sys
import tempfile
import time

FIX = pathlib.Path(tempfile.gettempdir()) / "quarry-parser-fixtures"
RESULTS: list[tuple[bool, str, str]] = []


def check(ok: bool, name: str, detail: str = "") -> bool:
    RESULTS.append((ok, name, detail))
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"   {detail}" if detail else ""))
    return ok


# ------------------------------------------------------------------ fixtures
def build_fixtures() -> None:
    import csv as _csv
    FIX.mkdir(exist_ok=True)
    rows = [["SKU", "Model", "Price", "Warranty"],
            ["MV3500", "Move/3500", "249.00", "24 months"],
            ["MV5000", "Move/5000", "329.00", "24 months"],
            ["DX8000", "Desk/5000", "189.00", "12 months"]]

    with open(FIX / "pricing.csv", "w", newline="") as f:
        _csv.writer(f).writerows(rows)

    from openpyxl import Workbook
    wb = Workbook(); ws = wb.active; ws.title = "Pricing"
    for r in rows:
        ws.append(r)
    wb.save(FIX / "pricing.xlsx")

    (FIX / "notes.md").write_text(
        "# Guide\n\n## Supervisor password\n\nThe default supervisor password is 0000.\n")
    (FIX / "raw.txt").write_text("Plain text with no structure at all. Serial 88213.\n")

    from PIL import Image, ImageDraw
    from reportlab.pdfgen import canvas
    from reportlab.lib.pagesizes import A4
    import pypdf

    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    c.drawString(72, 760, "COVER SHEET - Service Report 2026")
    c.drawString(72, 730, "Prepared by the service desk. Reference DIGITAL-7781.")
    c.save(); buf.seek(0)
    (FIX / "digital.pdf").write_bytes(buf.getvalue())

    pages = []
    for t in ["EXHIBIT A terminal serial 88213",
              "EXHIBIT B fault code BAD READ",
              "EXHIBIT C replaced 2026-08-14"]:
        im = Image.new("RGB", (1240, 1754), "white")
        ImageDraw.Draw(im).text((120, 300), t, fill="black")
        pages.append(im)
    ib = io.BytesIO()
    pages[0].save(ib, "PDF", save_all=True, append_images=pages[1:])
    (FIX / "scanned.pdf").write_bytes(ib.getvalue())

    ib.seek(0); buf.seek(0)
    w = pypdf.PdfWriter()
    for pg in pypdf.PdfReader(buf).pages:
        w.add_page(pg)
    for pg in pypdf.PdfReader(ib).pages:
        w.add_page(pg)
    with open(FIX / "mixed.pdf", "wb") as f:
        w.write(f)

    hdr = "| Parameter | Value | Notes |\n|---|---|---|\n"
    body = "\n".join(f"| Param {i:02d} | {i * 2} hours | padding words for row {i} |"
                     for i in range(1, 41))
    (FIX / "wide_table.md").write_text("## Battery\n\n" + hdr + body + "\n")


# ------------------------------------------------------------------- checks
def run() -> int:
    from quarry.adapters import parsers                          # noqa: F401
    from quarry.adapters.base import CHUNKERS, PARSERS, ParsedDoc
    from quarry.adapters import chunkers                         # noqa: F401
    from quarry.ingest.pipeline import pick_parser

    def parse(fn: str, params: dict | None = None, warm: bool = False):
        """Parse once, or twice and time the second.

        Docling initialises a format backend lazily, so the FIRST parse of a given
        format in a process pays a one-off cost: measured 3,686 ms for the first .xlsx
        against 155 ms steady-state. That is a real production characteristic of the
        ingest worker, not a bug, and timing assertions have to measure steady state or
        they just re-measure the import.
        """
        path = FIX / fn
        raw = path.read_bytes()
        name = pick_parser("", fn, None)
        parser = PARSERS.create(name)
        if warm:
            parser.parse(raw, fn, params or {})
        t0 = time.perf_counter()
        doc = parser.parse(raw, fn, params or {})
        return name, doc, (time.perf_counter() - t0) * 1000

    print("\nROUTING — the cheap parser must claim what it can handle")
    for fn, want in [("notes.md", "markdown"), ("raw.txt", "plaintext"),
                     ("pricing.xlsx", "docling"), ("pricing.csv", "docling"),
                     ("digital.pdf", "docling")]:
        got = pick_parser("", fn, None)
        check(got == want, f"{fn} -> {want}", f"got {got}")

    print("\nSPREADSHEETS — must be real text, not a decoded ZIP")
    for fn in ("pricing.xlsx", "pricing.csv"):
        _, d, ms = parse(fn, warm=True)
        check(not d.meta.get("suspect_binary"), f"{fn} is not binary",
              f"repl_ratio={d.meta.get('repl_char_ratio')}")
        check("MV3500" in d.text and "249.00" in d.text, f"{fn} values survived")
        check("SKU" in d.text and "Warranty" in d.text, f"{fn} HEADERS survived")
        check("PK\x03\x04" not in d.text, f"{fn} no ZIP magic bytes in output")
        check(ms < 1000, f"{fn} steady-state parse is fast", f"{ms:.0f}ms")

    print("\nCOLD START — a one-off per format, worth knowing about, not a failure")
    for fn in ("pricing.xlsx",):
        _, _, cold = parse(fn)          # fresh registry instance: pays backend init
        _, _, warm_ms = parse(fn, warm=True)
        check(True, f"{fn} cold={cold:.0f}ms warm={warm_ms:.0f}ms",
              "informational — the ingest worker pays this once per format")

    print("\nOCR — must fire exactly when there is no text layer, and not otherwise")
    _, d, _ = parse("digital.pdf", {"ocr": "auto"})
    check(d.meta["ocr_used"] is False, "digital.pdf does NOT trigger OCR")
    check("DIGITAL-7781" in d.text, "digital.pdf text layer read")

    _, d, _ = parse("scanned.pdf", {"ocr": "auto"})
    check(d.meta["ocr_used"] is True, "scanned.pdf DOES trigger OCR")
    check("88213" in d.text, "scanned.pdf content recovered by OCR")

    # The regression this whole change exists for.
    _, d_off, _ = parse("mixed.pdf", {"ocr": "never"})
    _, d_on, _ = parse("mixed.pdf", {"ocr": "auto"})
    lost = [k for k in ("88213", "BAD READ", "2026-08-14") if k not in d_off.text]
    check(len(lost) == 3, "mixed.pdf: old behaviour loses the scanned pages",
          f"missing {lost}")
    check(d_on.meta["ocr_used"] is True, "mixed.pdf DOES trigger OCR now")
    found = [k for k in ("88213", "BAD READ", "2026-08-14") if k in d_on.text]
    check(len(found) == 3, "mixed.pdf: all scanned exhibits recovered", f"found {found}")
    check("COVER SHEET" in d_on.text, "mixed.pdf digital page still present")

    print("\nTABLES — a split table must keep its header row")
    md = (FIX / "wide_table.md").read_text()
    chunks = CHUNKERS.create("recursive").chunk(ParsedDoc(text=md), {"max_tokens": 60})
    rowed = [c for c in chunks if "| Param " in c.content]
    hdr_ok = [c for c in rowed if "Parameter | Value | Notes" in c.content]
    check(len(rowed) > 1, "table actually split", f"{len(rowed)} chunks carry rows")
    check(len(hdr_ok) == len(rowed), "every row-carrying chunk kept the header",
          f"{len(hdr_ok)}/{len(rowed)}")
    check(all(c.heading for c in rowed), "every table chunk kept its section heading")

    print("\nREGRESSION — prose must be untouched by the table logic")
    prose = ParsedDoc(text=(FIX / "notes.md").read_text())
    for name in ("recursive", "sentence", "fixed"):
        ch = CHUNKERS.create(name).chunk(prose, {"max_tokens": 40})
        check(not any(c.content.lstrip().startswith("|") for c in ch),
              f"{name}: no spurious table header injected")

    print("\nSANITY ASSERTIONS — must flag binary, must stay quiet on real text")
    from quarry.adapters.parsers.docling_parser import _assert_sane
    zip_bytes = (FIX / "pricing.xlsx").read_bytes().decode("utf-8", "replace")
    check(_assert_sane(zip_bytes, "x.xlsx").get("suspect_binary") is True,
          "raw ZIP flagged as binary")
    check("suspect_binary" not in _assert_sane("## Battery\n\n16 hours.", "x.md"),
          "clean markdown not flagged")

    failed = [r for r in RESULTS if not r[0]]
    print(f"\n{'=' * 62}\n{len(RESULTS) - len(failed)}/{len(RESULTS)} passed")
    for _, n, d in failed:
        print(f"  FAILED: {n} {d}")
    return 1 if failed else 0


if __name__ == "__main__":
    build_fixtures()
    sys.exit(run())
