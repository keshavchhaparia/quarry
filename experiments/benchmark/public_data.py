"""Public datasets for the benchmark: where they come from, their licence, and why each is here.

Every loader returns (documents, questions):
  documents  [{"id", "title", "text"}], and "file", a file name without extension, where the set has one
  questions  [{"id", "text", "gold": {document id: grade}, "exclude": [document ids]}]
Files are downloaded once, at a fixed revision, into $QUARRY_BENCH_CACHE/data/<name>.
"""
from __future__ import annotations

import csv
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
GITHUB = "https://raw.githubusercontent.com/{repo}/{revision}/{path}"

MAX_QUESTIONS = 1000        # per set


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


def tables_as_markdown(text):
    """RAGBench writes a table as a JSON list of rows. Quarry's parsers write Markdown, so that is what
    it should be tested on."""
    start = text.find("[[")
    try:
        rows, length = json.JSONDecoder().raw_decode(text[start:]) if start >= 0 else ([], 0)
    except json.JSONDecodeError:
        return text
    if not rows or not all(isinstance(r, list) for r in rows):
        return text
    width = max(len(r) for r in rows)
    lines = ["| " + " | ".join(" ".join(str(c).replace("|", "\\|").split()) for c in r + [""] * (width - len(r))) + " |"
             for r in rows]
    table = "\n".join([lines[0], "|" + "---|" * width, *lines[1:]])
    return "\n\n".join(filter(None, (text[:start].strip(), table, text[start + length:].strip())))


def load_ragbench(folder):
    """Every distinct context passage is a document. Gold is the passages holding a sentence the
    dataset's annotator (an LLM) marked relevant; a key like "2e" means passage 2, sentence e."""
    docs, questions, seen = {}, [], set()
    for split in ("train", "validation", "test"):
        for r in read_jsonl(folder / f"{split}.jsonl"):
            for text in r["documents"]:
                docs.setdefault(text_id(text), {"id": text_id(text), "title": "", "text": tables_as_markdown(text)})
            keys = [re.match(r"\d+", k) for k in r["all_relevant_sentence_keys"] or []]
            positions = {int(m.group()) for m in keys if m}
            gold = {text_id(r["documents"][p]): 1 for p in sorted(positions) if p < len(r["documents"])}
            if gold and r["question"] not in seen:
                seen.add(r["question"])
                questions.append({"id": r["id"], "text": r["question"], "gold": gold})
    return list(docs.values()), questions


def load_tables(folder):
    """A corpus, questions and test judgments as separate tables. Some sets call the id "_id"."""
    def rows(name):
        return [{"id": r.get("_id") or r.get("id"), **r} for r in read_jsonl(folder / name)]

    docs = [{"id": d["id"], "title": d.get("title") or "", "text": d["text"]} for d in rows("corpus.jsonl")]
    gold: dict[str, dict[str, int]] = {}
    for r in read_jsonl(folder / "test.jsonl"):
        if int(r["score"]) > 0:
            gold.setdefault(r["query-id"], {})[r["corpus-id"]] = int(r["score"])
    questions = [{"id": q["id"], "text": q["text"], "gold": gold[q["id"]]}
                 for q in rows("queries.jsonl") if q["id"] in gold]
    return docs, questions


def load_watsonx(folder):
    docs = [{"id": d["doc_id"], "title": "", "text": d["md_document"]} for d in read_jsonl(folder / "corpus.jsonl")]
    questions = [{"id": q["question_id"], "text": q["question"],
                  "gold": {d.strip(): 1 for d in q["correct_answer_document_ids"].split(",")}}
                 for split in ("train", "test") for q in read_jsonl(folder / f"{split}.jsonl")]
    return docs, questions


def load_xquad(folder):
    """Reading comprehension turned into retrieval: find the paragraph a question was written for."""
    docs, questions = {}, []
    for r in read_jsonl(folder / "validation.jsonl"):
        docs[text_id(r["context"])] = {"id": text_id(r["context"]), "title": "", "text": r["context"]}
        questions.append({"id": r["id"], "text": r["question"], "gold": {text_id(r["context"]): 1}})
    return list(docs.values()), questions


def load_wands(folder):
    """Product search. Exact matches grade 2, partial matches 1, as the dataset's authors rank them."""
    def rows(name):
        with (folder / name).open(newline="") as f:
            return list(csv.DictReader(f, delimiter="\t"))

    docs = []
    for p in rows("product.csv"):
        features = "\n".join(f"- {x.strip()}" for x in (p["product_features"] or "").split("|") if x.strip())
        docs.append({"id": p["product_id"], "title": p["product_name"],
                     "text": "\n\n".join(filter(None, (p["product_class"], p["product_description"], features)))})
    grades = {"Exact": 2, "Partial": 1}
    gold: dict[str, dict[str, int]] = {}
    for r in rows("label.csv"):
        if r["label"] in grades:
            gold.setdefault(r["query_id"], {})[r["product_id"]] = grades[r["label"]]
    questions = [{"id": q["query_id"], "text": q["query"], "gold": gold[q["query_id"]]}
                 for q in rows("query.csv") if q["query_id"] in gold]
    return docs, questions


def load_longembed(folder):
    docs = [{"id": d["doc_id"], "title": "", "text": d["text"]} for d in read_jsonl(folder / "corpus.jsonl")]
    gold: dict[str, dict[str, int]] = {}
    for r in read_jsonl(folder / "qrels.jsonl"):
        gold.setdefault(r["qid"], {})[r["doc_id"]] = 1
    questions = [{"id": q["qid"], "text": q["text"], "gold": gold[q["qid"]]}
                 for q in read_jsonl(folder / "queries.jsonl") if q["qid"] in gold]
    return docs, questions


def load_t2ragbench(folder):
    """Questions that name the company, about report pages that often do not. The file name is made of the
    company and the year the dataset gives for each page."""
    docs, questions = {}, []
    for path in sorted(folder.glob("*.jsonl")):
        for r in read_jsonl(path):
            docs.setdefault(r["context_id"], {"id": r["context_id"], "title": "", "text": r["context"],
                                              "file": f"{r['company_name']}_{r['report_year']}"})
            if r["question"].strip():            # a few are blank
                questions.append({"id": r["id"], "text": r["question"], "gold": {r["context_id"]: 1}})
    return list(docs.values()), questions


# --------------------------------------------------------------------------------- specs
@dataclass(frozen=True)
class Spec:
    kind: str           # the kind of data, as reported
    # "tune" and "heldout" make the averages. The others are tests of their own: "named" (questions name
    # the company), "fresh" (held out since 2027-01-02, never used to choose anything), "language"
    role: str
    why: str
    licence: str
    repo: str
    revision: str
    files: dict         # local name -> path in the repository
    load: Callable
    host: str = HUB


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


NO_LICENCE = "not stated: scores only, no text republished"
COIR_FILES = {"corpus.jsonl": "corpus/corpus-00000-of-00001.parquet", "test.jsonl": "data/test-00000-of-00001.parquet",
              "queries.jsonl": "queries/queries-00000-of-00001.parquet"}
XQUAD = ("google/xquad", "51adfef1c1287aab1d2d91b5bead9bcfb9c68583")
LONGEMBED = ("dwzhu/LongEmbed", "10039a580487dacecf79db69166e17ace3ede392")


def longembed_files(name):
    return {f"{part}.jsonl": f"{name}/{part}.jsonl" for part in ("corpus", "queries", "qrels")}


SPECS |= {
    "tatqa": Spec(
        "tables", "tune", "financial report pages: tables with a few lines of text around them",
        "CC BY 4.0", *RAGBENCH, ragbench_files("tatqa"), load_ragbench),
    "cosqa": Spec(
        "code", "tune", "web search questions answered by Python functions", NO_LICENCE,
        "CoIR-Retrieval/cosqa", "0846fa3b963a21bead36e9fab61451fc83b777a6", COIR_FILES, load_tables),
    "xquad-es": Spec(
        "Spanish", "tune", "encyclopedia paragraphs in a language close to English", "CC BY-SA 4.0",
        *XQUAD, {"validation.jsonl": "xquad.es/validation-00000-of-00001.parquet"}, load_xquad),
    "xquad-hi": Spec(
        "Hindi", "heldout", "encyclopedia paragraphs in a non-Latin script", "CC BY-SA 4.0",
        *XQUAD, {"validation.jsonl": "xquad.hi/validation-00000-of-00001.parquet"}, load_xquad),
    "finqa": Spec(
        "tables", "heldout", "tables from annual reports, a different source than tatqa",
        "CC BY 4.0", *RAGBENCH, ragbench_files("finqa"), load_ragbench),
    "stackoverflow": Spec(
        "code", "heldout", "programming questions and answers mixing prose and code", NO_LICENCE,
        "CoIR-Retrieval/stackoverflow-qa", "67c8d0ffd93a57d311218b4cfaf323133e6579aa", COIR_FILES, load_tables),
    "wands": Spec(
        "products", "heldout", "a furniture catalogue with short shopping searches and graded matches", "MIT",
        "wayfair/WANDS", "3b74dcf4ba29ab8ff3e6a50b5b09fc627cb882b5",
        {f"{part}.csv": f"dataset/{part}.csv" for part in ("product", "query", "label")}, load_wands, GITHUB),
    "2wikimqa": Spec(
        "long documents", "heldout", "long articles where the answer sits in one passage", NO_LICENCE,
        *LONGEMBED, longembed_files("2wikimqa"), load_longembed),
    "qmsum": Spec(
        "long documents", "heldout", "meeting transcripts: long, spoken, without headings", NO_LICENCE,
        *LONGEMBED, longembed_files("qmsum"), load_longembed),
}


T2RAGBENCH = ("G4KMU/t2-ragbench", "adf7fe1541ac37351ce1142544d8e3b43010ed92")


def t2ragbench_files(name):
    return {f"{s}.jsonl": f"data/{name}/{s}/metadata.jsonl" for s in ("train", "dev", "test")}


SPECS |= {
    "named-tatdqa": Spec(
        "tables, company named", "named", "questions that name the company, which only the file name has",
        "CC BY 4.0", *T2RAGBENCH, t2ragbench_files("TAT-DQA"), load_t2ragbench),
    "named-finqa": Spec(
        "tables, company named", "named", "the same for pages of older annual reports",
        "CC BY 4.0", *T2RAGBENCH, t2ragbench_files("FinQA"), load_t2ragbench),
    "named-convfinqa": Spec(
        "tables, company named", "named", "other questions, partly about the same reports as named-finqa",
        "CC BY 4.0", *T2RAGBENCH, {"turn_0.jsonl": "data/ConvFinQA/turn_0.jsonl"}, load_t2ragbench),
}


XPQA = ("mteb/XPQARetrieval", "fc4624be978945a0ceebbc4b85737258fe26330b")


def xpqa_files(language):
    return {local: f"{language}-{language}-{part}/test-00000-of-00001.parquet"
            for local, part in (("corpus.jsonl", "corpus"), ("queries.jsonl", "queries"), ("test.jsonl", "qrels"))}


SPECS |= {
    "watsonxdocs": Spec(
        "product documentation", "fresh", "a software product's online documentation, with questions people asked about it",
        "Apache 2.0", "ibm-research/watsonxDocsQA", "f7da4b6d8a8c4609c49fda06af3bea29b6ef9be4",
        {"corpus.jsonl": "corpus/train-00000-of-00001.parquet", "train.jsonl": "question_answers/train-00000-of-00001.parquet",
         "test.jsonl": "question_answers/test-00000-of-00001.parquet"}, load_watsonx),
    "medicalqa": Spec(
        "medical", "fresh", "short questions and answers about illnesses, many of them about similar ones",
        "CC0", "mteb/medical_qa", "a77efe81ec0c03aff7fecde742a5c9c4c46f6005",
        {"corpus.jsonl": "corpus.jsonl", "queries.jsonl": "queries.jsonl", "test.jsonl": "default.jsonl"}, load_tables),
    "lobbying": Spec(
        "legal", "fresh", "summaries of US bills, found by their official titles",
        "CC BY 4.0", "mteb/legalbench_corporate_lobbying", "f43436957b41692dd3e1b06a6d7116cd09f6a1db",
        {"corpus.jsonl": "corpus.jsonl", "queries.jsonl": "queries.jsonl", "test.jsonl": "qrels/test.jsonl"}, load_tables),
    "germanquad": Spec(
        "German", "language", "encyclopedia passages and questions written in German", "CC BY 4.0",
        "mteb/germanquad-retrieval", "9af36714ebd9bba5235c4b9862779adaddbfae52",
        {"corpus.jsonl": "corpus/data-00000-of-00001.arrow", "queries.jsonl": "queries/data-00000-of-00001.arrow",
         "test.jsonl": HUB.format(repo="mteb/germanquad-retrieval-qrels", revision="ed232776ce5d736028c1da18e81ab7048969f369",
                                  path="test/data-00000-of-00001.arrow")}, load_tables),
    **{f"xpqa-{short}": Spec(
        language, "language", "shoppers' questions and short answers about products", "CDLA-Sharing 1.0",
        *XPQA, xpqa_files(code), load_tables)
       for short, code, language in (("de", "deu", "German"), ("fr", "fra", "French"), ("ja", "jpn", "Japanese"))},
}


def names(selection: str) -> list[str]:
    """"all" ("tune" and "heldout"), one role, or a comma-separated list of set names."""
    if selection == "all":
        return names("tune") + names("heldout")
    if selection in {s.role for s in SPECS.values()}:
        return [n for n, s in SPECS.items() if s.role == selection]
    chosen = selection.split(",")
    unknown = [n for n in chosen if n not in SPECS]
    if unknown:
        raise SystemExit(f"unknown sets {unknown}. available: {sorted(SPECS)}")
    return chosen


def _table_to_jsonl(blob: bytes, kind: str) -> bytes:
    import io

    import pyarrow as pa
    import pyarrow.parquet as pq
    table = pq.read_table(io.BytesIO(blob)) if kind == ".parquet" else pa.ipc.open_stream(blob).read_all()
    return "\n".join(json.dumps(r) for r in table.to_pylist()).encode()


def fetch(name: str) -> Path:
    spec, folder = SPECS[name], CACHE / "data" / name
    folder.mkdir(parents=True, exist_ok=True)
    for local, remote in spec.files.items():
        if (folder / local).exists():
            continue
        url = (remote if remote.startswith("https://")
               else spec.host.format(repo=spec.repo, revision=spec.revision, path=remote))
        print(f"  downloading {url}", flush=True)
        with urllib.request.urlopen(url) as r:
            blob = r.read()
        if (kind := Path(remote).suffix) in (".parquet", ".arrow"):
            blob = _table_to_jsonl(blob, kind)
        partial = folder / f"{local}.part"
        partial.write_bytes(blob)
        partial.replace(folder / local)
    return folder


def merge_copies(docs, questions):
    """Keep one of each group of identical documents: a copy of the right answer is just as right."""
    first, kept = {}, []
    for d in docs:
        key = (d["title"], d["text"], d.get("file"))
        if key not in first:
            first[key] = d["id"]
            kept.append(d)
    name = {d["id"]: first[d["title"], d["text"], d.get("file")] for d in docs}
    for q in questions:
        gold = {}
        for doc, grade in q["gold"].items():
            doc = name.get(doc, doc)
            gold[doc] = max(grade, gold.get(doc, 0))
        q["gold"] = gold
    return kept, questions


def load(name: str):
    """(documents, questions), with an even sample of the questions when there are very many."""
    docs, questions = merge_copies(*SPECS[name].load(fetch(name)))
    step = max(1, -(-len(questions) // MAX_QUESTIONS))
    return docs, questions[::step]
