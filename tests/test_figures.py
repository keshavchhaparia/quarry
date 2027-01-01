"""Images travel with the chunk they stand in."""
from __future__ import annotations

import io
from types import SimpleNamespace

import pytest

from quarry.adapters.base import CHUNKERS, ParsedDoc, RawChunk
from quarry.adapters import chunkers  # noqa: F401  (registers them)
from quarry.ingest.enrich import apply_parent_child
from quarry.ingest.figures import attach, marker, to_png

FIGURES = [{"n": n, "page": n + 1, "width": 200, "height": 200, "caption": ""} for n in range(2)]
TEXT = (f"## Cards\n\n{'Hold the card with the chip facing up. ' * 12}\n\n{marker(0)}\n\n"
        f"## Ports\n\n{'The cable goes in on the left side. ' * 12}\n\n{marker(1)}")


def numbers(chunk):
    return [f["n"] for f in chunk.meta.get("figures", [])]


@pytest.mark.parametrize("chunker", ["recursive", "sentence", "fixed"])
def test_each_image_lands_on_the_text_beside_it(chunker):
    chunks = CHUNKERS.create(chunker).chunk(ParsedDoc(text=TEXT), {"max_tokens": 60, "overlap": 0})
    attach(chunks, FIGURES, "doc")
    assert sorted(n for c in chunks for n in numbers(c)) == [0, 1]
    assert "chip" in next(c.content for c in chunks if 0 in numbers(c))
    assert "cable" in next(c.content for c in chunks if 1 in numbers(c))
    assert not any("figure:" in c.content for c in chunks)
    assert next(c for c in chunks if 1 in numbers(c)).meta["figures"][0]["url"] == "/v1/documents/doc/figures/1"


def test_a_parent_carries_the_images_of_its_children():
    chunks = apply_parent_child(ParsedDoc(text=TEXT), "recursive", {}, child_tokens=60)
    attach(chunks, FIGURES, "doc")
    assert sorted(n for c in chunks if c.is_parent for n in numbers(c)) == [0, 1]
    assert sorted(n for c in chunks if not c.is_parent for n in numbers(c)) == [0, 1]


def test_a_chunk_with_only_an_image_is_found_by_its_heading():
    chunk = RawChunk(content=marker(0), heading="Contents of the box")
    attach([chunk], FIGURES, "doc")
    assert chunk.content == "Contents of the box" and numbers(chunk) == [0]


def test_printed_labels_take_the_place_of_the_marker():
    chunk = RawChunk(content=f"The keypad.\n\n{marker(0)}\n\nPress a key.")
    attach([chunk], [{**FIGURES[0], "text": "Menu key, Enter key"}], "doc")
    assert chunk.content == "The keypad.\n[Image: Menu key, Enter key]\n\nPress a key."


def test_text_without_images_is_left_alone():
    chunk = RawChunk(content="As shown in figure:3 above.")
    attach([chunk], FIGURES, "doc")
    assert chunk.content == "As shown in figure:3 above." and "figures" not in chunk.meta


def test_icons_are_skipped_and_large_images_scaled_down():
    Image = pytest.importorskip("PIL.Image")            # comes with Docling
    assert to_png(Image.new("RGB", (400, 20)), 128, 2000) is None
    png, width, height = to_png(Image.new("CMYK", (4000, 1000)), 128, 2000)
    assert (width, height) == (2000, 500) and Image.open(io.BytesIO(png)).size == (2000, 500)


def test_the_parser_saves_images_and_marks_their_place():
    pytest.importorskip("docling_core")
    from docling_core.types.doc import DoclingDocument, DocItemLabel, ImageRef
    from PIL import Image
    from quarry.adapters.parsers.docling_parser import _take_figures
    doc = DoclingDocument(name="manual")
    doc.add_text(DocItemLabel.TEXT, "Seat the card.")
    for size in (200, 20):
        picture = doc.add_picture(image=ImageRef.from_pil(Image.new("RGB", (size, size), "red"), 72))
        for label in ("Card slot", "Card slot", "Chip"):
            doc.add_text(DocItemLabel.TEXT, label, parent=picture)
    doc.add_text(DocItemLabel.TEXT, "Now press OK.")
    figures, described = _take_figures(doc)
    assert list(figures) == [0] and figures[0].startswith(b"\x89PNG") and described[0]["width"] == 200
    assert described[0]["text"] == "Card slot, Chip"
    text = doc.export_to_markdown()
    assert text.index("Seat") < text.index(marker(0)) < text.index("Now press")
    assert "base64" not in doc.model_dump_json()


def test_the_route_serves_a_saved_image(monkeypatch):
    from fastapi.testclient import TestClient
    from quarry.api import routes
    from quarry.api.app import app
    saved = {"collections/kb/documents/7b0e7a5e-4b1c-4c53-9b1c-0a2f3a1d6c11/figures/0.png": b"png"}
    monkeypatch.setattr(routes, "store", lambda: SimpleNamespace(exists=saved.__contains__, get=saved.get))
    monkeypatch.setattr(routes, "conn", lambda: _Rows({"collection_id": "kb"}))
    client, token = TestClient(app), {"Authorization": "Bearer test-token"}
    url = "/v1/documents/7b0e7a5e-4b1c-4c53-9b1c-0a2f3a1d6c11/figures"
    found = client.get(f"{url}/0", headers=token)
    assert (found.status_code, found.content, found.headers["content-type"]) == (200, b"png", "image/png")
    assert client.get(f"{url}/1", headers=token).status_code == 404
    assert client.get(f"{url}/0").status_code == 401


@pytest.mark.parametrize("version, parsed_again", [("old", True), ("current", False)])
def test_uploading_a_file_again_parses_it_only_if_the_parser_is_newer(monkeypatch, version, parsed_again):
    from fastapi.testclient import TestClient
    from quarry.api import routes
    from quarry.api.app import app
    meta = {"pipeline_version": routes.PIPELINE_VERSION if version == "current" else 1}
    monkeypatch.setattr(routes, "conn", lambda: _Rows({
        "id": "d", "collection_id": "kb", "filename": "a.pdf", "mime": "application/pdf", "byte_size": 1,
        "parse_status": "ready", "meta": meta}))
    jobs = []
    monkeypatch.setattr(routes.queue, "enqueue", lambda *job: jobs.append(job) or "job")
    answer = TestClient(app).post("/v1/collections/kb/documents", files=[("files", ("a.pdf", b"x"))],
                                  headers={"Authorization": "Bearer test-token"})
    assert answer.json()[0]["job_id"] == ("job" if parsed_again else None)
    assert bool(jobs) is parsed_again


class _Rows:
    """A database connection and cursor in one, that always finds `row`."""
    def __init__(self, row):
        self.row = row

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def cursor(self):
        return self

    def execute(self, *_):
        pass

    def fetchone(self):
        return self.row
