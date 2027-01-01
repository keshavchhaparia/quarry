"""One command: public datasets through the real service, scored and timed.

    python bench.py run --label before                     tuning sets, the default (fast) path
    python bench.py run --label after --sets wixqa,emanual
    python bench.py run --label after --request '{"hybrid_weight": 0}'
    python bench.py compare before after                   paired differences with 95% intervals
    python bench.py sets | down | delete

A run downloads what is missing, starts Postgres and Redis in Docker and this checkout's API and
worker, uploads and indexes each set once, asks every question, then times a sample of questions one
at a time. Needs Docker, the service's requirements, and pyarrow. See PROTOCOL.md for the rules.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import public_data
import stack
from messy import MESSY
from scoring import METRICS, mean_interval, percentiles, score

RESULTS = Path(__file__).resolve().parent / "results"
QUESTION_SCORES = public_data.CACHE / "scores"       # per question, local only
INDEX = {"chunker": {"name": "recursive", "params": {"max_tokens": 200}}}
DEPTH = 50              # chunks per question when scoring: enough for ten distinct documents
SCORING_CLIENTS = 3
TIMED_QUESTIONS = 200
WARMUP_QUESTIONS = 20
UPLOAD_BATCH = 200


# -------------------------------------------------------------------------------- ingest
def as_markdown(doc):
    return f"# {doc['title']}\n\n{doc['text']}" if doc["title"] else doc["text"]


def upload(client, name, docs):
    """Upload a set once. Returns {"kb_id", "documents": {service id: [dataset ids]}}: documents
    with identical text share one service id."""
    state = public_data.CACHE / "run" / f"{name}.json"
    if state.exists():
        saved = json.loads(state.read_text())
        if client.get(f"/v1/collections/{saved['kb_id']}").status_code == 200:
            return saved
    docs = [d for d in docs if d["text"].strip() or d["title"].strip()]
    kb_id = client.post("/v1/collections", json={"name": name, "slug": f"{name}-{int(time.time())}"}).json()["id"]
    documents: dict[str, list[str]] = {}
    for i in range(0, len(docs), UPLOAD_BATCH):
        batch = docs[i:i + UPLOAD_BATCH]
        files = [("files", (f"{d.get('file', n)}.md", as_markdown(d).encode(),
                            "text/markdown")) for n, d in enumerate(batch, i)]
        response = client.post(f"/v1/collections/{kb_id}/documents", files=files)
        response.raise_for_status()
        for d, row in zip(batch, response.json()):
            documents.setdefault(row["id"], []).append(d["id"])
    while True:
        rows = client.get(f"/v1/collections/{kb_id}/documents").json()
        waiting = sum(r["parse_status"] in ("pending", "parsing") for r in rows)
        if any(r["parse_status"] == "failed" for r in rows):
            raise SystemExit(f"{name}: some documents failed to parse")
        if not waiting:
            break
        time.sleep(3)
    saved = {"kb_id": kb_id, "documents": documents}
    state.write_text(json.dumps(saved))
    return saved


def build(client, kb_id, config):
    """Build the index, or get the existing one: the service does not rebuild the same config."""
    index = client.post(f"/v1/collections/{kb_id}/indexes", json={"name": "benchmark", "config": config}).json()
    while index["status"] not in ("ready", "failed"):
        time.sleep(2)
        index = client.get(f"/v1/indexes/{index['id']}").json()
    if index["status"] == "failed":
        raise SystemExit(f"index build failed: {index['error']}")
    return index


# ------------------------------------------------------------------------------- scoring
def ask(client, body):
    response = client.post("/v1/retrieve", json=body)
    response.raise_for_status()
    return response.json()


def score_questions(client, body, questions, documents):
    def one(q):
        hits = ask(client, {**body, "k": DEPTH, "query": q["text"]})["hits"]
        return score([d for h in hits for d in documents[h["document_id"]]], q["gold"], q.get("exclude") or ())
    with ThreadPoolExecutor(SCORING_CLIENTS) as pool:
        return list(pool.map(one, questions))


def time_questions(client, body, questions):
    """One request at a time at the index's own k. Returns {stage: {"p50", "p95"}}."""
    step = max(1, len(questions) // TIMED_QUESTIONS)
    sample = questions[::step][:TIMED_QUESTIONS]
    for q in sample[:WARMUP_QUESTIONS]:
        ask(client, {**body, "query": q["text"]})
    timings = [ask(client, {**body, "query": q["text"]})["timings_ms"] for q in sample]
    return {stage: percentiles([t[stage] for t in timings]) for stage in timings[0]}


def machine():
    cpu = platform.processor()
    if platform.system() == "Darwin":
        cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
    return {"cpu": cpu, "cores": os.cpu_count(), "torch_threads": int(stack.THREADS)}


def run(args):
    request = json.loads(args.request)
    config = {**INDEX, **json.loads(args.index)}
    result = {"label": args.label, "index": config, "request": request, "questions_as": args.questions_as, "machine": machine(), "sets": {}}
    QUESTION_SCORES.mkdir(parents=True, exist_ok=True)
    per_question = {}
    api_env = dict(pair.split("=", 1) for pair in args.api_env)
    with stack.service(api_env) as client:
        for name in public_data.names(args.sets):
            docs, questions = public_data.load(name)
            questions = questions[:: max(1, len(questions) // args.questions)][:args.questions] if args.questions else questions
            questions = [{**q, "text": MESSY[args.questions_as](q["text"])} for q in questions]
            saved = upload(client, name, docs)
            index = build(client, saved["kb_id"], config)
            body = {"index_id": index["id"], **request}
            rows = score_questions(client, body, questions, saved["documents"])
            per_question[name] = {m: [r[m] for r in rows] for m in METRICS}
            entry = {"kind": public_data.SPECS[name].kind, "chunks": index["chunk_count"], "questions": len(rows),
                     **{m: round(float(np.mean(per_question[name][m])), 4) for m in METRICS}}
            if not args.no_timing:
                entry["timings_ms"] = time_questions(client, body, questions)
                entry["load_average"] = round(os.getloadavg()[0], 1)
            result["sets"][name] = entry
            print(line(name, entry), flush=True)
    average = {m: [round(x, 4) for x in mean_interval([np.array(s[m]) for s in per_question.values()])] for m in METRICS}
    result["average"] = average
    print("average  " + "  ".join(f"{m} {v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]" for m, v in average.items()))
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{args.label}.json").write_text(json.dumps(result, indent=1) + "\n")
    (QUESTION_SCORES / f"{args.label}.json").write_text(json.dumps(per_question))


def line(name, e):
    text = f"{name:<10} {e['chunks']:>6} chunks {e['questions']:>4} q  " + "  ".join(f"{m} {e[m]:.3f}" for m in METRICS)
    if "timings_ms" in e:
        text += "  " + "  ".join(f"{s} {t['p50']:.0f}/{t['p95']:.0f}" for s, t in e["timings_ms"].items()) + " ms"
    return text


def compare(args):
    before, after = (json.loads((QUESTION_SCORES / f"{n}.json").read_text()) for n in (args.before, args.after))
    shared = [n for n in before if n in after]
    for metric in METRICS:
        print(metric)
        diffs = {n: np.array(after[n][metric]) - np.array(before[n][metric]) for n in shared}
        for name, d in [*diffs.items(), ("average", None)]:
            mean, low, high = mean_interval(list(diffs.values()) if d is None else [d])
            print(f"  {name:<10} {mean:+.4f}  [{low:+.4f}, {high:+.4f}]"
                  + ("" if d is None else f"  better {int((d > 1e-9).sum())} worse {int((d < -1e-9).sum())}"))


def show_sets(_):
    for name, s in public_data.SPECS.items():
        print(f"{name:<14} {s.role:<8} {s.kind:<18} {s.licence}\n{'':<15}{s.why}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(required=True)
    p = commands.add_parser("run")
    p.add_argument("--label", required=True, help="name of the result file")
    p.add_argument("--sets", default="tune", help="tune, heldout, all, or names separated by commas")
    p.add_argument("--request", default="{}", help="JSON fields added to each retrieve request")
    p.add_argument("--index", default="{}", help="JSON fields that replace parts of the index config")
    p.add_argument("--api-env", action="append", default=[], metavar="NAME=VALUE")
    p.add_argument("--questions", type=int, help="score an even sample of this many per set")
    p.add_argument("--questions-as", default="as asked", choices=list(MESSY), help="make them messy first")
    p.add_argument("--no-timing", action="store_true")
    p.set_defaults(do=run)
    p = commands.add_parser("compare")
    p.add_argument("before")
    p.add_argument("after")
    p.set_defaults(do=compare)
    commands.add_parser("sets").set_defaults(do=show_sets)
    commands.add_parser("down").set_defaults(do=lambda _: stack.stop_containers())
    commands.add_parser("delete").set_defaults(do=lambda _: stack.stop_containers(delete_data=True))
    args = parser.parse_args()
    args.do(args)


if __name__ == "__main__":
    main()
