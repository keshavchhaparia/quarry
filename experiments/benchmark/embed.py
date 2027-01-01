"""Fill the vector cache in bulk, optionally on a GPU, before the worker needs it.

    python embed.py gte-base --sets tune --device mps

The worker embeds one document at a time, which wastes a GPU. This chunks every document exactly as
the worker does and embeds what is missing in large batches. It can be stopped and started again.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import embedders  # noqa: F401  (registers the candidates)
import public_data
from bench import INDEX, as_markdown
from vector_cache import VectorCache

SAVE_EVERY = 1024
LONG_TEXT, LONG_BATCH = 1500, 8      # characters; long texts in big batches do not fit in GPU memory


def chunks_of(docs, max_tokens=None, index=INDEX):
    """(embedded text, document id) for every chunk, made exactly as the worker makes them.
    `index` is an index config, and `max_tokens` overrides its chunk size."""
    from quarry.adapters import chunkers  # noqa: F401  (registers the chunkers)
    from quarry.adapters.base import CHUNKERS, ParsedDoc
    from quarry.ingest.pipeline import embedding_text
    chunker = CHUNKERS.create(index["chunker"]["name"])
    params = index["chunker"]["params"] | ({"max_tokens": max_tokens} if max_tokens else {})
    return [(embedding_text(chunk), d["id"]) for d in docs
            for chunk in chunker.chunk(ParsedDoc(text=as_markdown(d)), params)]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("embedder")
    parser.add_argument("--sets", default="tune")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-tokens", type=int, help="another chunk size than the benchmark's")
    parser.add_argument("--index", default=json.dumps(INDEX), help="index config, as for bench.py")
    args = parser.parse_args()
    os.environ["QUARRY_EMBED_DEVICE"] = args.device
    from quarry.adapters.base import EMBEDDERS
    embedder = EMBEDDERS.create(args.embedder)
    cache = VectorCache(public_data.CACHE / "vectors", args.embedder)
    from quarry.ingest.table_rows import row_texts
    for name in public_data.names(args.sets):
        chunks = [text for text, _ in chunks_of(public_data.load(name)[0], args.max_tokens, json.loads(args.index))]
        texts = list(dict.fromkeys(chunks + [row for text in chunks for row in row_texts(text)]))
        missing = [t for t, v in zip(texts, cache.get(texts)) if v is None]
        missing.sort(key=len)                     # similar lengths together: little padding
        to_embed, t0 = len(missing), time.time()
        while missing:
            size = LONG_BATCH if len(missing[min(SAVE_EVERY, len(missing)) - 1]) > LONG_TEXT else SAVE_EVERY
            part, missing = missing[:size], missing[size:]
            cache.put(part, embedder.encode(part))
        print(f"{args.embedder} {name}: {len(texts)} texts, {to_embed} embedded in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
