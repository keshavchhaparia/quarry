"""Do uploads slow questions down? Questions are timed alone, then while the worker embeds new documents.

    python busy.py [--set wixqa] [--documents 1500]
"""
from __future__ import annotations

import argparse
import time

import psycopg

import public_data
import stack
from bench import INDEX, as_markdown, build, upload
from load import burst
from scoring import percentiles


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--set", default="wixqa")
    parser.add_argument("--documents", type=int, default=1500)
    args = parser.parse_args()
    docs, questions = public_data.load(args.set)
    texts = [q["text"] for q in questions]
    stamp = f"\n\nCopy made at {time.time()}."          # new text, so that no cached vector is used
    with stack.service() as client:
        body = {"index_id": build(client, upload(client, args.set, docs)["kb_id"], INDEX)["id"]}
        burst(stack.API, body, texts, 2)
        alone = percentiles(burst(stack.API, body, texts, 1)[0])
        kb = client.post("/v1/collections", json={"name": "busy", "slug": f"busy-{int(time.time())}"}).json()["id"]
        files = [("files", (f"{n}.md", (as_markdown(d) + stamp).encode(), "text/markdown"))
                 for n, d in enumerate(docs[:args.documents])]
        for i in range(0, len(files), 200):
            client.post(f"/v1/collections/{kb}/documents", files=files[i:i + 200]).raise_for_status()
        parsing = percentiles(burst(stack.API, body, texts, 1)[0])
        while any(r["parse_status"] in ("pending", "parsing") for r in client.get(f"/v1/collections/{kb}/documents").json()):
            time.sleep(1)
        index = client.post(f"/v1/collections/{kb}/indexes", json={"name": "busy", "config": INDEX}).json()
        time.sleep(3)
        embedding = percentiles(burst(stack.API, body, texts, 1)[0])
        status = client.get(f"/v1/indexes/{index['id']}").json()["status"]
        print({"alone": alone, "while documents are parsed": parsing, "while an index is built": embedding,
               "still building at the end": status == "building"})
    with psycopg.connect(stack.DATABASE_URL, autocommit=True) as c:         # the API has no delete
        c.execute("DELETE FROM quarry.collections WHERE id = %s", (kb,))


if __name__ == "__main__":
    main()
