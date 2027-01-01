"""Real PDFs through the service: research papers, and questions about their text, tables and pictures.

    python papers.py --label papers --folder <folder with pdf/ and open_ragbench/>

Papers and questions come from Open RAG Bench (vectara/open_ragbench, CC BY-NC 4.0): an LLM wrote each
question and its answer from one section of one paper. The service gets the PDF files and uses its default
index, so this covers parsing, chunking and search together. Needs the environment with Docling.

Half of the papers with questions are for finding problems ("open"), the other half confirm a fix ("closed").
"""
from __future__ import annotations

import argparse
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import bench
import public_data
import stack

DEPTH = 10
COMMON = set("the a an of to in and or for is are was were be by with on at as from that this these those it its can "
             "which how what when where who why does do did has have had not no than then such their they also into "
             "between each using used use based may more most other some over under both while via per".split())


def words(text):
    return {w for w in re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", text.lower()) if w not in COMMON and len(w) > 1}


def upload(client, folder):
    """{"kb_id", "documents": {service id: paper}, "seconds"}, uploading once."""
    state = public_data.CACHE / "run" / "papers.json"
    if state.exists():
        return json.loads(state.read_text())
    files = sorted((folder / "pdf").glob("*.pdf"))
    kb_id = client.post("/v1/collections", json={"name": "papers", "slug": f"papers-{int(time.time())}"}).json()["id"]
    start, documents = time.time(), {}
    for f in files:
        row = client.post(f"/v1/collections/{kb_id}/documents", files=[("files", (f.name, f.read_bytes(), "application/pdf"))])
        row.raise_for_status()
        documents[row.json()[0]["id"]] = f.stem
    while True:
        rows = client.get(f"/v1/collections/{kb_id}/documents").json()
        waiting = sum(r["parse_status"] in ("pending", "parsing") for r in rows)
        print(f"{len(rows) - waiting}/{len(rows)} parsed, {time.time() - start:.0f} s", flush=True)
        if not waiting:
            break
        time.sleep(30)
    failed = [(documents[r["id"]], r["parse_error"]) for r in rows if r["parse_status"] == "failed"]
    saved = {"kb_id": kb_id, "documents": documents, "seconds": round(time.time() - start), "failed": failed}
    state.write_text(json.dumps(saved))
    return saved


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--label", required=True)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--index", default="{}", help="JSON index config. Default: the service's own")
    parser.add_argument("--request", default="{}")
    args = parser.parse_args()
    queries, gold, answers = (json.loads((args.folder / "open_ragbench" / f"{n}.json").read_text())
                              for n in ("queries", "qrels", "answers"))
    with stack.service({}) as client, ThreadPoolExecutor(bench.SCORING_CLIENTS) as pool:
        saved = upload(client, args.folder)
        index = bench.build(client, saved["kb_id"], json.loads(args.index))
        papers = sorted({gold[q]["doc_id"] for q in queries} & set(saved["documents"].values()))
        closed = set(papers[1::2])
        asked = [q for q in queries if gold[q]["doc_id"] in papers]

        def one(q):
            hits = bench.ask(client, {**json.loads(args.request), "index_id": index["id"], "query": queries[q]["query"], "k": DEPTH})["hits"]
            found = [saved["documents"][h["document_id"]] == gold[q]["doc_id"] for h in hits]
            wanted = words(answers[q]) - words(queries[q]["query"])
            read = words(" ".join(h["content"] for h in hits[:5]))
            return {"id": q, "half": "closed" if gold[q]["doc_id"] in closed else "open", "source": queries[q]["source"],
                    "paper first": found[0], "paper in top 5": any(found[:5]),
                    "answer words in top 5": len(wanted & read) / len(wanted) if wanted else None}
        rows = list(pool.map(one, asked))
    measures = ("paper first", "paper in top 5", "answer words in top 5")
    result = {"papers": len(saved["documents"]), "failed": len(saved["failed"]), "parse_seconds": saved["seconds"],
              "chunks": index["chunk_count"], "scores": {}}
    for group in ("open", "closed", "all", *sorted({r["source"] for r in rows})):
        some = [r for r in rows if group in ("all", r["half"], r["source"])]
        result["scores"][group] = {"questions": len(some), **{m: round(float(np.mean([r[m] for r in some if r[m] is not None])), 3) for m in measures}}
        print(f"{group:18}", result["scores"][group], flush=True)
    (bench.RESULTS / f"{args.label}.json").write_text(json.dumps(result, indent=1) + "\n")
    (bench.QUESTION_SCORES / f"{args.label}.json").write_text(json.dumps(rows))


if __name__ == "__main__":
    main()
