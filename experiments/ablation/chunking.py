"""Chunking ablation: the retrieval config is fixed (one dense model), only chunking varies.

A variant name encodes the chunking:

  recursive-200            RecursiveChunker(max_tokens=200), heading prefix embedded (prod)
  recursive-200-nohead     same chunks, heading NOT prepended before embedding
  sentence-200 / fixed-200 Quarry's SentenceChunker / FixedTokenChunker (overlap 20)
  pc-section-120           enrich.apply_parent_child(recursive, child 120, strategy "section")
  pc-size-120              same, strategy "size" (consecutive children packed to a budget)
  pc-section-120-dedup     as pc-section, but a parent is returned at most once in the top-3
  recursive-200-k5         any variant with `-kN` returns top-N instead of top-3, to compare
                           at MATCHED context size (a variant that wins only by returning
                           more words should lose to the baseline given the same words)

Parent-child replicates prod's query SQL: children are embedded and ranked, and each hit
returns its PARENT's heading and content (`COALESCE(p.content, c.content)`). Prod does not
dedupe, so two children of one parent return that parent twice; `-dedup` shows the cost.

The judge always sees `heading + content` of what is returned, so `-nohead` changes only
what is embedded. Scoring is the same as run.py: suff@3 from the LLM judge on every corpus
with answers, hit@3 on ac with gold re-mapped onto each chunking by word containment (>=0.6),
exactly as build_corpora.build_ac does.

Judge results are cached in results/chunking_judge_cache.json keyed on query id + a hash of
the context text, so identical contexts are graded once across variants. This script never
writes run.py's judge_cache.json or ablation.json (another run may own them).

    PYTHONPATH=. uv run --env-file <your env file> python experiments/ablation/chunking.py \
        [--model bge-small|gte] variant [variant ...]
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

import quarry.adapters.chunkers.simple  # noqa: F401  (registers the chunkers)
from quarry.adapters.base import CHUNKERS, ParsedDoc
from quarry.ingest.enrich import apply_parent_child

from build_corpora import CORPORA, DUET, MANUAL_B_DOCS, _words
from run import CONFIGS, JUDGE_MODEL, JUDGE_PROMPT, RESULTS, Dense

K = 3
GOLD_CONTAINMENT = 0.6           # same threshold as build_corpora.build_ac
PARENT_MULTIPLE = 3              # prod default (enrich_cfg.parent_multiple)
JUDGE_THREADS = 12
CORPUS_NAMES = ["ac", "manual-a", "manual-a-fig", "manual-b", "syn-saas", "syn-isp", "syn-clinic", "syn-retail"]
OUT_FILE = RESULTS / "chunking.json"
CACHE_FILE = RESULTS / "chunking_judge_cache.json"


# ----------------------------------------------------------------------------- variants
def parse_variant(name: str) -> dict:
    """`{chunker}-{tokens}[-nohead][-kN]` or `pc-{section|size}-{child_tokens}[-dedup][-kN]`."""
    parts = name.split("-")
    k = next((int(p[1:]) for p in parts if p[0] == "k" and p[1:].isdigit()), K)
    if parts[0] == "pc":
        return {"chunker": "recursive", "tokens": int(parts[2]), "parent": parts[1],
                "heading": True, "dedup": "dedup" in parts[3:], "k": k}
    return {"chunker": parts[0], "tokens": int(parts[1]), "parent": None,
            "heading": "nohead" not in parts[2:], "dedup": False, "k": k}


def sources(corpus: str) -> list[tuple[str, str]]:
    """(source name, raw text) per document, named as build_corpora names them."""
    if corpus in ("manual-a", "manual-a-fig"):
        return [("manual-a.pdf", (CORPORA / corpus / "parsed.md").read_text())]
    if corpus == "manual-b":
        return [(p.stem, p.read_text()) for p in sorted(MANUAL_B_DOCS.glob("*.md"))]
    if corpus == "ac":
        return [(p.name, p.read_text()) for p in sorted((DUET / "profiles/ac_support/kb").glob("*.md"))]
    return [(p.name, p.read_text()) for p in sorted((CORPORA / corpus / "docs").glob("*.md"))]


def _show(heading, content) -> str:
    """What the caller (and the judge) sees for one hit, as in run.py's chunk `text`."""
    return f"{heading.strip()}\n\n{content}" if heading else content


def build_units(corpus: str, v: dict) -> list[dict]:
    """Embedded units. Each carries what it embeds and what it RETURNS (itself, or its parent)."""
    units = []
    for source, text in sources(corpus):
        doc = ParsedDoc(text=text)
        if v["parent"]:
            raw = apply_parent_child(doc, v["chunker"], {}, child_tokens=v["tokens"],
                                     parent_multiple=PARENT_MULTIPLE,
                                     strategy="section" if v["parent"] == "section" else "size")
        else:
            raw = CHUNKERS.create(v["chunker"]).chunk(doc, {"max_tokens": v["tokens"]})
        children = [rc for rc in raw if not rc.is_parent]
        for n, rc in enumerate(children):
            ret = raw[rc.parent_ordinal] if rc.parent_ordinal is not None else rc
            uid = f"{source}#{n}"          # per-document numbering, as build_corpora.chunk
            units.append({
                "id": uid, "source": source, "content": rc.content,
                "embed": _show(rc.heading if v["heading"] else None, rc.content),
                "ret_key": f"{source}@{ret.ordinal}" if v["parent"] else uid,
                "ret_content": ret.content, "ret_text": _show(ret.heading, ret.content),
            })
    return units


# ----------------------------------------------------------------------------- queries
def load_queries(corpus: str, units: list[dict]) -> list[dict]:
    if corpus != "ac":
        return json.loads((CORPORA / corpus / "queries.json").read_text())
    return ac_queries(units)


def ac_queries(units: list[dict]) -> list[dict]:
    """build_ac's gold mapping, applied to the RETURNED text of each unit, so a parent that
    contains the judge's gold chunk counts as a hit just like the chunk itself would."""
    sys.path.insert(0, str(DUET))
    from duet.knowledge.chunking import chunk_markdown

    duet_chunks = {}
    for source, text in sources("ac"):
        duet_chunks.update({c.chunk_id: c for c in chunk_markdown(source, text, 200)})
    returned = {}
    for u in units:
        returned.setdefault(u["ret_key"], (u["source"], _words(u["ret_content"])))
    cases = json.loads((DUET / "experiments/retrieval/data/ac/labelled.json").read_text())
    out = []
    for c in cases:
        if not (c["need_kb"] and c["gen_need_kb"] and c["split"] == "test" and c["reference"]):
            continue
        gold = set()
        for gid in c["gold"]:
            dc = duet_chunks[gid]
            gw = _words(dc.content if hasattr(dc, "content") else dc.text)
            for key, (src, qw) in returned.items():
                if src == gid.split("#")[0] and qw and len(qw & gw) / min(len(qw), len(gw)) >= GOLD_CONTAINMENT:
                    gold.add(key)
        if gold:
            out.append({"id": c["id"], "query": c["reference"], "gold": sorted(gold)})
    return out


# ----------------------------------------------------------------------------- retrieve + score
def retrieve(units: list[dict], queries: list[dict], model: str, dedup: bool, k: int) -> list[list[dict]]:
    """Top-K returned units per query. Without dedup a parent can appear more than once."""
    arm = Dense(model)
    arm.index([u["embed"] for u in units])
    tops = []
    for q in queries:
        order = np.argsort(-arm.scores(q["query"]))
        picked, seen = [], set()
        for i in order:
            u = units[i]
            if dedup and u["ret_key"] in seen:
                continue
            seen.add(u["ret_key"])
            picked.append(u)
            if len(picked) == k:
                break
        tops.append(picked)
    return tops


def judge(queries, tops, cache) -> list[int]:
    from openai import OpenAI
    client = OpenAI()

    def grade(q, top):
        ctx = "\n\n---\n\n".join(u["ret_text"] for u in top)
        key = f"{q['id']}|{hashlib.sha1(ctx.encode()).hexdigest()}"
        if key not in cache:
            resp = client.chat.completions.create(
                model=JUDGE_MODEL, temperature=0, response_format={"type": "json_object"},
                messages=[{"role": "user", "content": JUDGE_PROMPT.format(q=q["query"], a=q["answer"], ctx=ctx)}])
            cache[key] = json.loads(resp.choices[0].message.content)["grade"]
        return cache[key]

    with cf.ThreadPoolExecutor(JUDGE_THREADS) as ex:
        grades = list(ex.map(lambda qt: grade(*qt), zip(queries, tops)))
    CACHE_FILE.write_text(json.dumps(cache))
    return grades


def run_corpus(corpus: str, v: dict, model: str, cache: dict) -> dict:
    units = build_units(corpus, v)
    queries = load_queries(corpus, units)
    tops = retrieve(units, queries, model, v["dedup"], v["k"])
    row = {
        "chunks": len(units),
        "returned_units": len({u["ret_key"] for u in units}),
        "chunk_words": round(float(np.mean([len(u["content"].split()) for u in units])), 1),
        "returned_words": round(float(np.mean([len(u["ret_text"].split()) for u in units])), 1),
        "ctx_words@3": round(float(np.mean([sum(len(u["ret_text"].split()) for u in t) for t in tops])), 1),
        "n": len(queries),
        "k": v["k"],          # suff@3 / hit@3 / ctx_words@3 below are at this k
    }
    if corpus == "ac":
        row["hit@3"] = round(float(np.mean([bool({u["ret_key"] for u in t} & set(q["gold"]))
                                            for q, t in zip(queries, tops)])), 3)
        row["main"] = row["hit@3"]
    else:
        grades = judge(queries, tops, cache)
        row["suff@3"] = round(float(np.mean([g == 2 for g in grades])), 3)
        row["partial+@3"] = round(float(np.mean([g >= 1 for g in grades])), 3)
        row["main"] = row["suff@3"]
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="bge-small", choices=[c for c in CONFIGS if len(CONFIGS[c]["arms"]) == 1
                                                              and CONFIGS[c]["arms"][0][0] == "dense"])
    ap.add_argument("variants", nargs="+")
    args = ap.parse_args()
    model = CONFIGS[args.model]["arms"][0][1]
    results = json.loads(OUT_FILE.read_text()) if OUT_FILE.exists() else {}
    cache = json.loads(CACHE_FILE.read_text()) if CACHE_FILE.exists() else {}
    for name in args.variants:
        v = parse_variant(name)
        row = {c: run_corpus(c, v, model, cache) for c in CORPUS_NAMES}
        mains = [row[c]["main"] for c in CORPUS_NAMES]
        judged = [row[c]["main"] for c in CORPUS_NAMES if c != "ac"]
        row["macro"] = round(float(np.mean(mains)), 3)
        row["macro_judged"] = round(float(np.mean(judged)), 3)
        row["worst"] = round(float(np.min(mains)), 3)
        row["worst_corpus"] = CORPUS_NAMES[int(np.argmin(mains))]
        row["ctx_words@3_mean"] = round(float(np.mean([row[c]["ctx_words@3"] for c in CORPUS_NAMES])), 1)
        results[f"{name}|{args.model}"] = row
        OUT_FILE.write_text(json.dumps(results, indent=1))
        print(f"{name:<24} {args.model:<9} macro {row['macro']:.3f} judged {row['macro_judged']:.3f} "
              f"worst {row['worst']:.3f} ({row['worst_corpus']}) ctx {row['ctx_words@3_mean']:.0f}w | "
              + " ".join(f"{c}={row[c]['main']:.2f}" for c in CORPUS_NAMES), flush=True)


if __name__ == "__main__":
    main()
