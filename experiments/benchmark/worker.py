"""Quarry's ingest worker, unchanged except that document vectors are cached on disk."""
from public_data import CACHE
from vector_cache import cached

from quarry.adapters import embedders  # noqa: F401  (registers the embedders)
from quarry.adapters.base import EMBEDDERS
from quarry.ingest.worker import run

for name, embedder_class in list(EMBEDDERS.items()):
    EMBEDDERS[name] = cached(embedder_class, CACHE / "vectors")

if __name__ == "__main__":
    run()
