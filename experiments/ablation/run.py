"""Retrieval ablation: which components earn their latency, on two corpora.

Each CONFIG is a list of first-stage arms fused with weighted RRF, then an optional
cross-encoder rerank over the fused top-N, then optional MMR. Everything runs in memory
on CPU, one query at a time (how a live call hits Quarry), and per-stage latency is timed.

Scoring:
  ac        hit@1, hit@3, MRR@10 against judge-labelled gold chunks
  manual-a  sufficiency@3: an LLM judge (JUDGE_PROMPT below) says the top-3
            context fully supports the human answer (grade 2). Cached in judge_cache.json.

    PYTHONPATH=. uv run --env-file <your env file> python experiments/ablation/run.py [config ...]
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import math
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

from quarry.retrieval.query import mmr_select

HERE = Path(__file__).parent
CORPORA = HERE / "corpora"
RESULTS = HERE / "results"
JUDGE_MODEL = "gpt-4.1-mini"
RRF_K = 60
RERANK_POOL = 20
TOKEN = re.compile(r"[a-z0-9]+")

# ----------------------------------------------------------------------------- models
_cache: dict = {}


def _model(kind: str, name: str):
    key = (kind, name)
    if key not in _cache:
        from sentence_transformers import CrossEncoder, SentenceTransformer, SparseEncoder
        cls = {"dense": SentenceTransformer, "sparse": SparseEncoder, "rerank": CrossEncoder}[kind]
        _cache[key] = cls(name, device="cpu")
    return _cache[key]


QUERY_PREFIX = {"BAAI/bge-small-en-v1.5": "Represent this sentence for searching relevant passages: ",
                "BAAI/bge-base-en-v1.5": "Represent this sentence for searching relevant passages: "}


# ----------------------------------------------------------------------------- arms
class Dense:
    def __init__(self, name):
        self.name, self.m = name, _model("dense", name)

    def index(self, texts):
        self.docs = self.m.encode(texts, normalize_embeddings=True, batch_size=16)

    def scores(self, q):
        qv = self.m.encode([QUERY_PREFIX.get(self.name, "") + q], normalize_embeddings=True)[0]
        self.last_qv = qv
        return self.docs @ qv


class BM25:
    """Okapi BM25 (k1=1.5, b=0.75). Quarry's SQL keyword arm is ts_rank_cd, which is not BM25."""
    name = "bm25"

    def index(self, texts):
        self.toks = [TOKEN.findall(t.lower()) for t in texts]
        self.avg = sum(map(len, self.toks)) / len(self.toks)
        df = Counter(w for t in self.toks for w in set(t))
        n = len(self.toks)
        self.idf = {w: math.log(1 + (n - d + 0.5) / (d + 0.5)) for w, d in df.items()}
        self.tf = [Counter(t) for t in self.toks]

    def scores(self, q):
        qs = TOKEN.findall(q.lower())
        out = np.zeros(len(self.toks))
        for i, (tf, toks) in enumerate(zip(self.tf, self.toks)):
            norm = 1.5 * (1 - 0.75 + 0.75 * len(toks) / self.avg)
            out[i] = sum(self.idf.get(w, 0) * tf[w] * 2.5 / (tf[w] + norm) for w in qs if w in tf)
        return out


class Sparse:
    """Learned sparse (SPLADE-style). Inference-free models encode the query with a lookup only."""

    def __init__(self, name):
        self.name, self.m = name, _model("sparse", name)

    def index(self, texts):
        self.docs = self.m.encode_document(texts, batch_size=8, convert_to_tensor=True).to_dense()

    def scores(self, q):
        qv = self.m.encode_query([q], convert_to_tensor=True).to_dense()[0]
        return (self.docs @ qv).cpu().numpy()


# ----------------------------------------------------------------------------- configs
CONFIGS = {
    # first stage only
    "gte":                  {"arms": [("dense", "thenlper/gte-base", 1.0)]},
    "bge-small":            {"arms": [("dense", "BAAI/bge-small-en-v1.5", 1.0)]},
    "bm25":                 {"arms": [("bm25", None, 1.0)]},
    "splade-pp":            {"arms": [("sparse", "prithivida/Splade_PP_en_v1", 1.0)]},
    "os-sparse":            {"arms": [("sparse", "opensearch-project/opensearch-neural-sparse-encoding-doc-v3-distill", 1.0)]},
    # hybrids (prod today ~ gte + keyword at weight 0.5)
    "gte+bm25":             {"arms": [("dense", "thenlper/gte-base", 1.0), ("bm25", None, 0.5)]},
    "gte+splade":           {"arms": [("dense", "thenlper/gte-base", 1.0), ("sparse", "prithivida/Splade_PP_en_v1", 0.5)]},
    "gte+os":               {"arms": [("dense", "thenlper/gte-base", 1.0), ("sparse", "opensearch-project/opensearch-neural-sparse-encoding-doc-v3-distill", 0.5)]},
    "gte+bm25+os":          {"arms": [("dense", "thenlper/gte-base", 1.0), ("bm25", None, 0.3), ("sparse", "opensearch-project/opensearch-neural-sparse-encoding-doc-v3-distill", 0.5)]},
    # + rerank over the fused top-20
    "gte+bm25 >minilm":     {"arms": [("dense", "thenlper/gte-base", 1.0), ("bm25", None, 0.5)], "rerank": "cross-encoder/ms-marco-MiniLM-L6-v2"},
    "gte+bm25 >bge-rr":     {"arms": [("dense", "thenlper/gte-base", 1.0), ("bm25", None, 0.5)], "rerank": "BAAI/bge-reranker-base"},
    "gte+bm25 >mxbai-xs":   {"arms": [("dense", "thenlper/gte-base", 1.0), ("bm25", None, 0.5)], "rerank": "mixedbread-ai/mxbai-rerank-xsmall-v1"},
    "gte+os >minilm":       {"arms": [("dense", "thenlper/gte-base", 1.0), ("sparse", "opensearch-project/opensearch-neural-sparse-encoding-doc-v3-distill", 0.5)], "rerank": "cross-encoder/ms-marco-MiniLM-L6-v2"},
    # + MMR (diversity) at the end
    "gte+bm25 mmr.7":       {"arms": [("dense", "thenlper/gte-base", 1.0), ("bm25", None, 0.5)], "mmr": 0.7},
    # round 2: low keyword weight, and bge-small (the embedder that fits the latency budget)
    "gte+bm25@.25":         {"arms": [("dense", "thenlper/gte-base", 1.0), ("bm25", None, 0.25)]},
    "bge+bm25@.25":         {"arms": [("dense", "BAAI/bge-small-en-v1.5", 1.0), ("bm25", None, 0.25)]},
    "bge+splade@.5":        {"arms": [("dense", "BAAI/bge-small-en-v1.5", 1.0), ("sparse", "prithivida/Splade_PP_en_v1", 0.5)]},
    "bge+os@.5":            {"arms": [("dense", "BAAI/bge-small-en-v1.5", 1.0), ("sparse", "opensearch-project/opensearch-neural-sparse-encoding-doc-v3-distill", 0.5)]},
    "bge >minilm":          {"arms": [("dense", "BAAI/bge-small-en-v1.5", 1.0)], "rerank": "cross-encoder/ms-marco-MiniLM-L6-v2"},
    "bge+bm25@.25 >minilm": {"arms": [("dense", "BAAI/bge-small-en-v1.5", 1.0), ("bm25", None, 0.25)], "rerank": "cross-encoder/ms-marco-MiniLM-L6-v2"},
    "bge+bm25@.25 >bge-rr": {"arms": [("dense", "BAAI/bge-small-en-v1.5", 1.0), ("bm25", None, 0.25)], "rerank": "BAAI/bge-reranker-base"},
}


def build_arm(kind, name):
    return {"dense": Dense, "sparse": Sparse}[kind](name) if kind != "bm25" else BM25()


def rrf(score_lists, weights):
    fused = np.zeros(len(score_lists[0]))
    for s, w in zip(score_lists, weights):
        ranks = np.empty(len(s))
        ranks[np.argsort(-s)] = np.arange(1, len(s) + 1)
        fused += w / (RRF_K + ranks)
    return fused


# ----------------------------------------------------------------------------- run
def run_config(cfg_name, corpus):
    cfg = CONFIGS[cfg_name]
    chunks = json.loads((CORPORA / corpus / "chunks.json").read_text())
    queries = json.loads((CORPORA / corpus / "queries.json").read_text())
    texts = [c["text"] for c in chunks]
    arms = []
    for kind, name, w in cfg["arms"]:
        arm = build_arm(kind, name)
        arm.index(texts)
        arms.append((arm, w))
    dense_arm = next((a for a, _ in arms if isinstance(a, Dense)), None)
    reranker = _model("rerank", cfg["rerank"]) if cfg.get("rerank") else None
    if reranker:
        reranker.predict([("warm", "up")])
    timings, rankings = {"first": [], "rerank": []}, []
    for q in queries:
        t0 = time.perf_counter()
        fused = rrf([a.scores(q["query"]) for a, _ in arms], [w for _, w in arms])
        order = list(np.argsort(-fused))
        t1 = time.perf_counter()
        if reranker:
            pool = order[:RERANK_POOL]
            s = reranker.predict([(q["query"], texts[i]) for i in pool])
            order = [pool[i] for i in np.argsort(-np.asarray(s))] + order[RERANK_POOL:]
        if cfg.get("mmr") and dense_arm is not None:
            top = order[:RERANK_POOL]
            order = mmr_select(top, dense_arm.docs[top], dense_arm.last_qv, 10, cfg["mmr"])
        t2 = time.perf_counter()
        timings["first"].append((t1 - t0) * 1000)
        timings["rerank"].append((t2 - t1) * 1000)
        rankings.append([chunks[i]["id"] for i in order[:10]])
    return chunks, queries, rankings, timings


def score_ac(queries, rankings):
    hit1 = np.mean([bool(set(r[:1]) & set(q["gold"])) for q, r in zip(queries, rankings)])
    hit3 = np.mean([bool(set(r[:3]) & set(q["gold"])) for q, r in zip(queries, rankings)])
    mrr = np.mean([next((1 / (i + 1) for i, c in enumerate(r) if c in q["gold"]), 0) for q, r in zip(queries, rankings)])
    return {"hit@1": round(hit1, 3), "hit@3": round(hit3, 3), "mrr": round(mrr, 3)}


# The judge asks whether the retrieved context alone supports the expected answer.
JUDGE_PROMPT = """You are grading a RETRIEVAL system, not an answer generator.

QUESTION: {q}

EXPECTED ANSWER: {a}

RETRIEVED CONTEXT:
{ctx}

Could a competent assistant produce the expected answer using ONLY the retrieved context
above? The answer need not appear verbatim — some expected answers are DERIVED (applying a
rule, doing arithmetic, comparing two figures). What matters is whether every fact needed
is present in the context.

Grade:
  2 = fully sufficient; every needed fact is present
  1 = partially sufficient; some needed facts present, at least one missing
  0 = insufficient; the context does not support the answer

Return JSON: {{"grade": 0|1|2, "missing": "<what was missing, or empty>"}}"""


def score_sufficiency(chunks, queries, rankings, k=3, ns=""):
    """`ns` prefixes the judge-cache key. The key is question id + chunk ids, and corpora
    built from one source share ids (manual-a and manual-a-fig both have manual-a.pdf#0..20
    with different text), so comparing such corpora needs a per-corpus namespace."""
    from openai import OpenAI
    client = OpenAI()
    by_id = {c["id"]: c for c in chunks}
    cache_file = RESULTS / "judge_cache.json"
    cache = json.loads(cache_file.read_text()) if cache_file.exists() else {}

    def grade(q, r):
        ids = r[:k]
        key = f"{ns}{q['id']}|{'|'.join(sorted(ids))}"
        if key not in cache:
            ctx = "\n\n---\n\n".join(by_id[i]["text"] for i in ids)
            resp = client.chat.completions.create(
                model=JUDGE_MODEL, temperature=0, response_format={"type": "json_object"},
                messages=[{"role": "user", "content": JUDGE_PROMPT.format(q=q["query"], a=q["answer"], ctx=ctx)}])
            cache[key] = json.loads(resp.choices[0].message.content)["grade"]
        return cache[key]

    with cf.ThreadPoolExecutor(12) as ex:
        grades = list(ex.map(lambda qr: grade(*qr), zip(queries, rankings)))
    cache_file.write_text(json.dumps(cache))
    return {"suff@3": round(np.mean([g == 2 for g in grades]), 3),
            "partial+@3": round(np.mean([g >= 1 for g in grades]), 3)}


CORPUS_NAMES = ["ac", "manual-a", "manual-b", "syn-saas", "syn-isp", "syn-clinic", "syn-retail"]


def main(names):
    """Every corpus with judge-graded answers scores suff@3; ac (gold ids) also scores hit@k.
    `macro` averages suff@3 (ac: hit@3) over corpora so no single KB drives a decision."""
    RESULTS.mkdir(exist_ok=True)
    out_file = RESULTS / "ablation.json"
    results = json.loads(out_file.read_text()) if out_file.exists() else {}
    for name in names:
        row = {}
        for corpus in CORPUS_NAMES:
            chunks, queries, rankings, t = run_config(name, corpus)
            row[corpus] = score_ac(queries, rankings) if corpus == "ac" else score_sufficiency(chunks, queries, rankings)
            row[corpus]["p50_ms"] = round(float(np.percentile(np.add(t["first"], t["rerank"]), 50)), 1)
            row[corpus]["p95_ms"] = round(float(np.percentile(np.add(t["first"], t["rerank"]), 95)), 1)
        main_metric = [row[c]["hit@3"] if c == "ac" else row[c]["suff@3"] for c in CORPUS_NAMES]
        row["macro"] = round(float(np.mean(main_metric)), 3)
        row["worst"] = round(float(np.min(main_metric)), 3)
        row["p95_ms_max"] = max(row[c]["p95_ms"] for c in CORPUS_NAMES)
        results[name] = row
        out_file.write_text(json.dumps(results, indent=1))
        print(f"{name:<20} macro {row['macro']:.3f} worst {row['worst']:.3f} p95 {row['p95_ms_max']:>6.1f}ms | "
              + " ".join(f"{c}={m:.2f}" for c, m in zip(CORPUS_NAMES, main_metric)), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or list(CONFIGS))
