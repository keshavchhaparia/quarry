"""The Railway script and the Docker image use the same default embedder as the code."""
from __future__ import annotations

import pathlib
import re

from quarry.adapters.base import EMBEDDERS
from quarry.config import Settings

ROOT = pathlib.Path(__file__).parent.parent
DEFAULT = Settings.model_fields["default_embedder"].default


def test_railway_sets_the_default_embedder():
    script = (ROOT / "scripts/configure-railway.sh").read_text()
    assert re.findall(r"QUARRY_DEFAULT_EMBEDDER=([\w.-]+)", script) == [DEFAULT]


def test_the_image_holds_the_default_embedder():
    preloaded = re.search(r'PRELOAD_EMBEDDERS="([^"]*)"', (ROOT / "Dockerfile").read_text()).group(1).split()
    assert EMBEDDERS.create(DEFAULT).model_id in preloaded
