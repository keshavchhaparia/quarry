"""What a reranker adds to nDCG@10, and what it costs per query on this machine.

    python rerankers.py score   <model> [--sets tune] [--device mps]   quality, any device
    python rerankers.py time    <model> [--device mps]                 latency, on a quiet machine
    python rerankers.py table                                          both, as markdown

Candidates come from the running service: the top 30 chunks of the default (fast) path. They are saved
once, so every model re-scores exactly the same chunks. A cross-encoder scores each chunk on its
own, so one pass over 30 gives the result for every smaller depth. The new order blends the model's
with the first stage's, as the service does; `alone` is the gain if the model decided by itself.
Chunks past the depth keep their first-stage order.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time

import numpy as np

import public_data
from bench import DEPTH, INDEX, RESULTS, ask, build, upload
from scoring import mean_interval, percentiles, score

from quarry.retrieval.rerank import blended_order

DEPTHS = (10, 20, 30)
QUESTIONS = 200                 # an even sample per set
TIMED = 15                      # questions per depth, from the longest-text set
MAX_LENGTH = 512
FOLDER = public_data.CACHE / "rerank"
OUTPUT = RESULTS / "rerankers.json"


def candidates(names):
    """{set: [{"text", "gold", "exclude", "hits": [{"docs", "passage"}]}]}, from the service."""
    out, missing = {}, []
    for name in names:
        path = FOLDER / f"candidates-{name}.json"
        if path.exists():
            out[name] = json.loads(path.read_text())
        else:
            missing.append(name)
    if missing:
        import stack
        FOLDER.mkdir(parents=True, exist_ok=True)
        with stack.service() as client:
            for name in missing:
                docs, questions = public_data.load(name)
                saved = upload(client, name, docs)
                body = {"index_id": build(client, saved["kb_id"], INDEX)["id"], "k": DEPTH}
                rows = []
                for q in questions[:: max(1, len(questions) // QUESTIONS)][:QUESTIONS]:
                    hits = ask(client, {**body, "query": q["text"]})["hits"]
                    rows.append({"text": q["text"], "gold": q["gold"], "exclude": q.get("exclude") or [],
                                 "hits": [{"docs": saved["documents"][h["document_id"]],
                                           "passage": "\n\n".join(filter(None, (h["heading"], h["content"])))}
                                          for h in hits]})
                (FOLDER / f"candidates-{name}.json").write_text(json.dumps(rows))
                out[name] = rows
    return {n: out[n] for n in names}


def slug(model):
    return re.sub(r"[^a-z0-9]+", "-", model.lower())


def load_model(model, device, threads=4):
    import torch
    from sentence_transformers import CrossEncoder
    torch.set_num_threads(threads)
    kwargs = {"dtype": "float16" if device != "cpu" else "float32"}
    return CrossEncoder(model, device=device, max_length=MAX_LENGTH, model_kwargs=kwargs)


def ndcg(row, order):
    return score([d for i in order for d in row["hits"][i]["docs"]], row["gold"], row["exclude"])["ndcg@10"]


def update(model, values):
    results = json.loads(OUTPUT.read_text()) if OUTPUT.exists() else {}
    results.setdefault(model, {}).update(values)
    OUTPUT.write_text(json.dumps(results, indent=1) + "\n")


def score_model(args):
    data, encoder = candidates(public_data.names(args.sets)), None
    gains = {depth: {} for depth in DEPTHS}
    alone = {depth: {} for depth in DEPTHS}
    after = {depth: {} for depth in DEPTHS}
    before = {}
    for name, rows in data.items():
        path = FOLDER / f"{slug(args.model)}-{name}.json"
        if path.exists():
            scores = json.loads(path.read_text())
        else:
            encoder = encoder or load_model(args.model, args.device)
            top = max(DEPTHS)
            pairs = [(r["text"], h["passage"]) for r in rows for h in r["hits"][:top]]
            flat = iter(encoder.predict(pairs, batch_size=32).astype(float).tolist())
            scores = [[next(flat) for _ in r["hits"][:top]] for r in rows]
            if not np.isfinite([s for row in scores for s in row]).all():
                raise SystemExit(f"{args.model} gave non-finite scores on {name}")
            path.write_text(json.dumps(scores))
        base = np.array([ndcg(r, range(len(r["hits"]))) for r in rows])
        before[name] = round(float(base.mean()), 4)
        for depth in DEPTHS:
            def measure(order):
                return np.array([ndcg(r, [*order(s[:depth]), *range(len(s[:depth]), len(r["hits"]))])
                                 for r, s in zip(rows, scores)])
            values = measure(blended_order)
            gains[depth][name], after[depth][name] = values - base, round(float(values.mean()), 4)
            alone[depth][name] = measure(lambda s: np.argsort(-np.array(s), kind="stable")) - base
        print(name, before[name], {d: after[d][name] for d in DEPTHS}, flush=True)
    quality = {str(d): {"sets": after[d], "average": round(float(np.mean(list(after[d].values()))), 4),
                        "gain": [round(x, 4) for x in mean_interval(list(gains[d].values()))],
                        "gain_alone": round(mean_interval(list(alone[d].values()))[0], 4)} for d in DEPTHS}
    update("none", {"sets": before, "average": round(float(np.mean(list(before.values()))), 4)})
    update(args.model, {"quality": quality})
    print({d: q["gain"] for d, q in quality.items()})


def time_model(args):
    rows = candidates(["techqa"])["techqa"][:TIMED]
    encoder = load_model(args.model, args.device, args.threads)
    encoder.predict([("warm up", "warm up")] * 4)
    latency = {}
    for depth in DEPTHS:
        ms = []
        for r in rows:
            t0 = time.perf_counter()
            encoder.predict([(r["text"], h["passage"]) for h in r["hits"][:depth]], batch_size=32)
            ms.append((time.perf_counter() - t0) * 1000)
        latency[str(depth)] = percentiles(ms)
    update(args.model, {f"{args.device}_ms": latency, "threads": args.threads, "load_average": round(os.getloadavg()[0], 1)})
    print(args.model, latency)


def table(_):
    results = json.loads(OUTPUT.read_text())
    base = results["none"]
    print("| reranker | depth | " + " | ".join(base["sets"]) + " | average | gain (95% interval) | gain alone | added ms on CPU, p50 / p95 | on Apple GPU |")
    print("|---" * (len(base["sets"]) + 7) + "|")
    print("| none | | " + " | ".join(f"{v:.3f}" for v in base["sets"].values()) + f" | {base['average']:.3f} | | | | |")
    for model, r in results.items():
        for depth, q in r.get("quality", {}).items():
            ms = [r.get(f"{device}_ms", {}).get(depth) for device in ("cpu", "mps")]
            gain, low, high = q["gain"]
            print(f"| {model} | {depth} | " + " | ".join(f"{v:.3f}" for v in q["sets"].values())
                  + f" | {q['average']:.3f} | {gain:+.3f} ({low:+.3f} to {high:+.3f}) | {q['gain_alone']:+.3f} | "
                  + " | ".join(f"{m['p50']:.0f} / {m['p95']:.0f}" if m else "not measured" for m in ms) + " |")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(required=True)
    p = commands.add_parser("score")
    p.add_argument("model")
    p.add_argument("--sets", default="tune")
    p.add_argument("--device", default="cpu")
    p.set_defaults(do=score_model)
    p = commands.add_parser("time")
    p.add_argument("model")
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=4)
    p.set_defaults(do=time_model)
    commands.add_parser("table").set_defaults(do=table)
    args = parser.parse_args()
    args.do(args)


if __name__ == "__main__":
    main()
