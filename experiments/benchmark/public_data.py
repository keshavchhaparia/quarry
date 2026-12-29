"""Public datasets for the benchmark: where they come from, their licence, and why each is here.

Every loader returns (documents, questions):
  documents  [{"id", "title", "text"}]
  questions  [{"id", "text", "gold": {document id: grade}, "exclude": [document ids]}]
Files are downloaded once, at a fixed revision, into $QUARRY_BENCH_CACHE/data/<name>.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

CACHE = Path(os.environ.get("QUARRY_BENCH_CACHE", Path(__file__).resolve().parent / "cache"))
HUB = "https://huggingface.co/datasets/{repo}/resolve/{revision}/{path}"


def read_jsonl(path):
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def text_id(text: str) -> str:
    return hashlib.sha1(text.encode()).hexdigest()[:12]


# ------------------------------------------------------------------------------ loaders
def load_wixqa(folder):
    docs = [{"id": a["id"], "title": a["title"], "text": a["contents"].removeprefix(a["title"]).strip()}
            for a in read_jsonl(folder / "wix_kb_corpus.jsonl")]
    questions = [{"id": f"{subset}-{i}", "text": r["question"], "gold": {d: 1 for d in r["article_ids"]}}
                 for subset, name in (("expert", "expertwritten.jsonl"), ("simulated", "simulated.jsonl"))
                 for i, r in enumerate(read_jsonl(folder / name))]
    return docs, questions


def load_beir(folder):
    docs = [{"id": d["_id"], "title": d.get("title", ""), "text": d["text"]}
            for d in read_jsonl(folder / "corpus.jsonl")]
    text_of = {d["id"]: f"{d['title']} {d['text']}".lower() for d in docs}
    gold: dict[str, dict[str, int]] = {}
    for line in (folder / "test.tsv").read_text().splitlines()[1:]:
        question_id, doc_id, grade = line.split("\t")
        if int(grade) > 0:
            gold.setdefault(question_id, {})[doc_id] = int(grade)
    questions = []
    for q in read_jsonl(folder / "queries.jsonl"):
        if q["_id"] in gold:
            # BEIR ignores a result that is the question itself. Equal ids alone do not prove that:
            # FiQA numbers questions and posts separately.
            is_document = q["text"].lower().strip() in text_of.get(q["_id"], "")
            questions.append({"id": q["_id"], "text": q["text"], "gold": gold[q["_id"]],
                              "exclude": [q["_id"]] if is_document else []})
    return docs, questions


def load_ragbench(folder):
    """Every distinct context passage is a document. Gold is the passages holding a sentence the
    dataset's annotator (an LLM) marked relevant; a key like "2e" means passage 2, sentence e."""
    docs, questions, seen = {}, [], set()
    for split in ("train", "validation", "test"):
        for r in read_jsonl(folder / f"{split}.jsonl"):
            for text in r["documents"]:
                docs.setdefault(text_id(text), {"id": text_id(text), "title": "", "text": text})
            keys = [re.match(r"\d+", k) for k in r["all_relevant_sentence_keys"] or []]
            positions = {int(m.group()) for m in keys if m}
            gold = {text_id(r["documents"][p]): 1 for p in sorted(positions) if p < len(r["documents"])}
            if gold and r["question"] not in seen:
                seen.add(r["question"])
                questions.append({"id": r["id"], "text": r["question"], "gold": gold})
    return list(docs.values()), questions


# --------------------------------------------------------------------------------- specs
@dataclass(frozen=True)
class Spec:
    kind: str           # the kind of data, as reported
    role: str           # "tune" or "heldout"
    why: str
    licence: str
    repo: str
    revision: str
    files: dict         # local name -> path in the repository
    load: Callable


BEIR_FILES = {"corpus.jsonl": "corpus.jsonl", "queries.jsonl": "queries.jsonl", "test.tsv": "qrels/test.tsv"}
RAGBENCH = ("galileo-ai/ragbench", "97808f3e5fd16ede40bbff6c2949af8139b2eb7b")


def ragbench_files(name):
    return {f"{s}.jsonl": f"{name}/{s}-00000-of-00001.parquet" for s in ("train", "validation", "test")}


SPECS = {
    "wixqa": Spec(
        "help center", "tune", "6,221 support articles and real customer questions: the main use of Quarry",
        "MIT", "Wix/WixQA", "d662dc42479c14e202eccd832f8c4b66a035c4cc",
        {"wix_kb_corpus.jsonl": "wix_kb_corpus/wix_kb_corpus.jsonl",
         "simulated.jsonl": "wixqa_simulated/test.jsonl",
         "expertwritten.jsonl": "wixqa_expertwritten/test.jsonl"}, load_wixqa),
    "fiqa": Spec(
        "finance forum", "tune", "opinionated posts that share few words with the question; 72,000 chunks, the size test",
        "not stated: scores only, no text republished", "mteb/fiqa",
        "5e59eeb3a7df6b85882112b747008547c21587ea", BEIR_FILES, load_beir),
    "scifact": Spec(
        "scientific text", "tune", "claims checked against paper abstracts: dense technical vocabulary",
        "claims CC BY 4.0, abstracts ODC-By 1.0 (upstream)", "mteb/scifact",
        "cf10ab6856b15b0e670ef8ae5dae4e266c12d035", BEIR_FILES, load_beir),
    "emanual": Spec(
        "product manual", "tune", "one small manual: the size of a typical single-product knowledge base",
        "CC BY 4.0", *RAGBENCH, ragbench_files("emanual"), load_ragbench),
    "techqa": Spec(
        "IT support notes", "tune", "error codes, versions and product names, with long questions (median 44 words)",
        "CC BY 4.0", *RAGBENCH, ragbench_files("techqa"), load_ragbench),
}


def names(selection: str) -> list[str]:
    """"tune", "heldout", "all", or a comma-separated list of set names."""
    if selection == "all":
        return list(SPECS)
    if selection in ("tune", "heldout"):
        return [n for n, s in SPECS.items() if s.role == selection]
    chosen = selection.split(",")
    unknown = [n for n in chosen if n not in SPECS]
    if unknown:
        raise SystemExit(f"unknown sets {unknown}. available: {sorted(SPECS)}")
    return chosen


def _parquet_to_jsonl(blob: bytes) -> bytes:
    import io

    import pyarrow.parquet as pq
    return "\n".join(json.dumps(r) for r in pq.read_table(io.BytesIO(blob)).to_pylist()).encode()


def fetch(name: str) -> Path:
    spec, folder = SPECS[name], CACHE / "data" / name
    folder.mkdir(parents=True, exist_ok=True)
    for local, remote in spec.files.items():
        if (folder / local).exists():
            continue
        url = HUB.format(repo=spec.repo, revision=spec.revision, path=remote)
        print(f"  downloading {url}", flush=True)
        with urllib.request.urlopen(url) as r:
            blob = r.read()
        if remote.endswith(".parquet"):
            blob = _parquet_to_jsonl(blob)
        partial = folder / f"{local}.part"
        partial.write_bytes(blob)
        partial.replace(folder / local)
    return folder


def load(name: str):
    return SPECS[name].load(fetch(name))
