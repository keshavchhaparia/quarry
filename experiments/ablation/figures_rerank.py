"""Do inline figure descriptions still help once the retrieval path is chosen? And is pool 10 enough?

figure_placement.py measured figures with dense-only retrieval (inline +5 to +8 points). The
paths Quarry actually ships are different, so this re-measures on the 171 questions on manual A:

  fast      gte + BM25 (weight 0.5), RRF                   (default retrieve path)
  rr20      fast, then bge-reranker-base over the top 20   (opt-in rerank, QUARRY_RERANK_POOL=20)
  rr10      fast, then bge-reranker-base over the top 10   (half the rerank cost)

for plain / inline / separate figure corpora, graded sufficient@3 and @5 by the same judge and
cache as run.py. It also compares rr10 vs rr20 on all 7 ablation corpora, since that decides
whether halving the rerank cost is free.

The cross-encoder scores each (query, chunk) pair independently, so the pool-20 scores are
computed once and pool 10 is the same scores restricted to the first 10 fused candidates.

    PYTHONPATH=. uv run --env-file <your env file> python experiments/ablation/figures_rerank.py

Figures only (fast and rr10), on chosen corpora, judge cache namespaced per corpus (see run.score_sufficiency),
written to results/<out>.json; the pool comparison is skipped:

    ... figures_rerank.py --figures manual-a,manual-a-fig,manual-a-figz figures_zero
"""
from __future__ import annotations

import json
import re

import numpy as np
import torch

import run
from run import CONFIGS, CORPORA, CORPUS_NAMES, RESULTS, build_arm, rrf, score_ac, score_sufficiency

torch.set_num_threads(4)

PATH_CFG = "gte+bm25 >bge-rr"  # arms of the fast path + the reranker the branch ships
POOLS = (10, 20)
FIGURE_CORPORA = ("manual-a", "manual-a-fig", "manual-a-figsep")
KS = (3, 5)

# Question kinds seen in the local end-to-end run: diagram questions vs spec-table questions.
DIAGRAM = re.compile(r"diagram|figure|label|shown|show|illustrat|symbol|icon|picture|image|overview|look like|contents of", re.I)
SPEC = re.compile(r"weigh|dimension|voltage|temperature|humidity|specification|capacity|\bmah\b|\bmm\b|size|frequency|power supply|mains|range", re.I)


def kind(question: str) -> str:
    if DIAGRAM.search(question):
        return "diagram"
    if SPEC.search(question):
        return "spec"
    return "other"


def rankings_for(corpus: str) -> tuple[list, list, dict]:
    """Rankings (top 10 chunk ids) per path for one corpus, with one reranker pass at the largest pool."""
    cfg = CONFIGS[PATH_CFG]
    chunks = json.loads((CORPORA / corpus / "chunks.json").read_text())
    queries = json.loads((CORPORA / corpus / "queries.json").read_text())
    texts = [c["text"] for c in chunks]
    arms = []
    for k, name, w in cfg["arms"]:
        arm = build_arm(k, name)
        arm.index(texts)
        arms.append((arm, w))
    reranker = run._model("rerank", cfg["rerank"])
    out = {"fast": [], **{f"rr{p}": [] for p in POOLS}}
    for q in queries:
        fused = rrf([a.scores(q["query"]) for a, _ in arms], [w for _, w in arms])
        order = list(np.argsort(-fused))
        out["fast"].append([chunks[i]["id"] for i in order[:10]])
        big = order[:max(POOLS)]
        s = np.asarray(reranker.predict([(q["query"], texts[i]) for i in big]))
        for p in POOLS:
            pool = big[:p]
            reordered = [pool[i] for i in np.argsort(-s[:p])] + order[p:]
            out[f"rr{p}"].append([chunks[i]["id"] for i in reordered[:10]])
    return chunks, queries, out


def grades(queries, rankings, k, ns=""):
    """Per-question grades, read back from the judge cache score_sufficiency just filled."""
    cache = json.loads((RESULTS / "judge_cache.json").read_text())
    return [cache[f"{ns}{q['id']}|{'|'.join(sorted(r[:k]))}"] for q, r in zip(queries, rankings)]


def figures(corpora, out, ns_per_corpus=False):
    """Figures under each path, @3 and @5, with per-question grades for flip analysis."""
    for corpus in corpora:
        ns = f"{corpus}::" if ns_per_corpus else ""
        chunks, queries, by_path = rankings_for(corpus)
        for path, rankings in by_path.items():
            for k in KS:
                agg = score_sufficiency(chunks, queries, rankings, k=k, ns=ns)
                g = grades(queries, rankings, k, ns)
                out["figures"][f"{path}/{corpus}/@{k}"] = {"suff": round(float(np.mean([x == 2 for x in g])), 3),
                                                          "partial+": agg["partial+@3"]}
                out["per_question"][f"{path}/{corpus}/@{k}"] = {q["id"]: x for q, x in zip(queries, g)}
                print(path, corpus, k, out["figures"][f"{path}/{corpus}/@{k}"], flush=True)
    out["kinds"] = {q["id"]: kind(q["query"]) for q in queries}
    out["questions"] = {q["id"]: q["query"] for q in queries}


def main():
    out = {"figures": {}, "pools": {}, "per_question": {}}
    figures(FIGURE_CORPORA, out)
    out["pools"]["manual-a"] = {p: out["figures"][f"{p}/manual-a/@3"]["suff"] for p in ("fast", "rr10", "rr20")}
    # 2. pool 10 vs 20 on the other ablation corpora (manual-a done above)
    for corpus in CORPUS_NAMES:
        if corpus == "manual-a":
            continue
        chunks, queries, by_path = rankings_for(corpus)
        row = {}
        for path, rankings in by_path.items():
            row[path] = (score_ac(queries, rankings)["hit@3"] if corpus == "ac"
                         else score_sufficiency(chunks, queries, rankings)["suff@3"])
        out["pools"][corpus] = row
        print("pools", corpus, row, flush=True)
    for path in ("fast", "rr10", "rr20"):
        vals = [out["pools"][c][path] for c in CORPUS_NAMES]
        out["pools"].setdefault("macro", {})[path] = round(float(np.mean(vals)), 3)
        out["pools"].setdefault("worst", {})[path] = round(float(np.min(vals)), 3)
    print("pools macro", out["pools"]["macro"], "worst", out["pools"]["worst"])
    (RESULTS / "figures_rerank.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    import sys
    if len(sys.argv) == 4 and sys.argv[1] == "--figures":
        POOLS = (10,)            # the shipped pool only; rr20 doubles the CPU time
        res = {"figures": {}, "per_question": {}}
        figures(sys.argv[2].split(","), res, ns_per_corpus=True)
        (RESULTS / f"{sys.argv[3]}.json").write_text(json.dumps(res, indent=1))
    else:
        main()
