"""Fill the vector cache in bulk, optionally on a GPU, before the worker needs it.

    python embed.py gte-base --sets tune --device mps

The worker embeds one document at a time, which wastes a GPU. This chunks every document exactly as
the worker does and embeds what is missing in large batches. It can be stopped and started again.
"""
from __future__ import annotations

import argparse
import os
import time

import public_data
from bench import INDEX, as_markdown
from vector_cache import VectorCache

SAVE_EVERY = 1024


def chunks_of(docs):
    """(embedded text, document id) for every chunk, made exactly as the worker makes them."""
    from quarry.adapters import chunkers  # noqa: F401  (registers the chunkers)
    from quarry.adapters.base import CHUNKERS, ParsedDoc
    from quarry.ingest.pipeline import embedding_text
    chunker = CHUNKERS.create(INDEX["chunker"]["name"])
    return [(embedding_text(chunk), d["id"]) for d in docs
            for chunk in chunker.chunk(ParsedDoc(text=as_markdown(d)), INDEX["chunker"]["params"])]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("embedder")
    parser.add_argument("--sets", default="tune")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    os.environ["QUARRY_EMBED_DEVICE"] = args.device
    import embedders  # noqa: F401  (registers the candidates as well as the shipped embedders)
    from quarry.adapters.base import EMBEDDERS
    embedder = EMBEDDERS.create(args.embedder)
    cache = VectorCache(public_data.CACHE / "vectors", args.embedder)
    for name in public_data.names(args.sets):
        texts = list(dict.fromkeys(text for text, _ in chunks_of(public_data.load(name)[0])))
        missing = [t for t, v in zip(texts, cache.get(texts)) if v is None]
        missing.sort(key=len)                     # similar lengths together: little padding
        t0 = time.time()
        for i in range(0, len(missing), SAVE_EVERY):
            part = missing[i:i + SAVE_EVERY]
            cache.put(part, embedder.encode(part))
        print(f"{args.embedder} {name}: {len(texts)} chunks, {len(missing)} embedded in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
