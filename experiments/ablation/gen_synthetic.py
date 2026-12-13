"""Synthetic KBs of different TYPES, so a retrieval choice is never tuned to one corpus.

Real corpora (manual-a, manual-b) are small and few. Each synthetic domain here is a fictional
company's knowledge base with its own document style, generated in three steps:

  1. outline   gpt-4.1 lists DOCS_PER_KB document titles, each with a format hint
               (steps, policy clauses, price/spec tables, FAQ, troubleshooting codes)
  2. docs      one call per document, 350-600 words, concrete facts (codes, SKUs, prices)
  3. queries   after chunking with Quarry's RecursiveChunker, sampled chunks get one
               question each, with the expected answer, in one of QUERY_STYLES

Scoring then works like manual-a: the judge checks the retrieved context is sufficient for
the expected answer, so gold does not depend on chunk boundaries.

    PYTHONPATH=. uv run --env-file <your env file> python experiments/ablation/gen_synthetic.py
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import random
from pathlib import Path

from openai import OpenAI

from build_corpora import CORPORA, _write, chunk  # noqa: E402  (same folder)

MODEL = "gpt-4.1"
DOCS_PER_KB = 24
QUERIES_PER_KB = 80
SEED = 11

DOMAINS = {
    "saas": "Ledgerly, a small-business accounting web app: account setup, invoices, bank feeds, "
            "tax settings, user roles, integrations, billing plans, API limits, error messages",
    "isp": "Northwind Fiber, a home internet provider: plans and prices, installation, router models, "
           "outage handling, contract terms, fees, moving house, parental controls, policy clauses",
    "clinic": "Harbor Family Clinic, an outpatient clinic's patient admin KB: appointments, insurance, "
              "billing codes, test preparation, prescriptions refills, records requests, visiting rules",
    "retail": "Mapleleaf Home, an online furniture shop: orders, delivery windows, assembly service, "
              "returns and refunds, warranty by product line, SKUs, care instructions, store credit",
}

QUERY_STYLES = {
    "paraphrase": "Ask it the way a customer would, using DIFFERENT words than the text (synonyms, "
                  "everyday language). Do not reuse the distinctive nouns from the text.",
    "keyword": "Ask about one exact identifier from the text (a code, SKU, plan name, fee, number).",
    "conversational": "Ask it casually and vaguely, the way someone types into a chat box, 6-14 words.",
    "detailed": "Ask a specific, complete question that needs two facts from the text.",
}


def llm(client, system, user, json_mode=False):
    kw = {"response_format": {"type": "json_object"}} if json_mode else {}
    r = client.chat.completions.create(model=MODEL, temperature=0.7, **kw,
                                       messages=[{"role": "system", "content": system},
                                                 {"role": "user", "content": user}])
    return r.choices[0].message.content


def build(client, name, brief, rng):
    d = CORPORA / f"syn-{name}"
    docs_dir = d / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    outline_file = d / "outline.json"
    if not outline_file.exists():
        outline = json.loads(llm(client, "You design knowledge bases. Return JSON only.",
                                 f"Company: {brief}\nList {DOCS_PER_KB} knowledge-base documents as JSON "
                                 '{"docs": [{"file": "kebab-name.md", "title": "...", "format": "..."}]}. '
                                 "Vary formats: numbered procedures, policy clauses, price/spec tables, FAQs, "
                                 "troubleshooting with codes. Topics must not overlap much.", json_mode=True))["docs"]
        outline_file.write_text(json.dumps(outline, indent=1))
    outline = json.loads(outline_file.read_text())

    def write_doc(doc):
        path = docs_dir / doc["file"]
        if not path.exists():
            path.write_text(llm(client,
                                f"You write one document of the knowledge base for: {brief}. Markdown: one '# Title', "
                                "then 3-7 '## Section' headings. 350-600 words. Invent concrete, specific facts "
                                "(codes, SKUs, prices, time limits) and state them plainly. Output only markdown.",
                                f"Title: {doc['title']}\nFormat: {doc['format']}"))

    with cf.ThreadPoolExecutor(8) as ex:
        list(ex.map(write_doc, outline))

    chunks = []
    for path in sorted(docs_dir.glob("*.md")):
        chunks += chunk(path.read_text(), path.name)
    queries_file = d / "queries.json"
    if queries_file.exists():
        _write(d, chunks, json.loads(queries_file.read_text()))
        return
    picks = [(c, rng.choice(list(QUERY_STYLES))) for c in rng.sample(chunks, min(QUERIES_PER_KB, len(chunks)))]

    def ask(i_pick):
        i, (c, style) = i_pick
        v = json.loads(llm(client, "You write evaluation questions for a retrieval system. Return JSON only.",
                           f"Text:\n{c['text']}\n\nWrite one question answerable from this text, and its answer.\n"
                           f"Style: {QUERY_STYLES[style]}\n"
                           'Return {"question": "...", "answer": "..."}', json_mode=True))
        return {"id": f"{name}-q{i:03d}", "query": v["question"], "answer": v["answer"],
                "style": style, "seed_chunk": c["id"]}

    with cf.ThreadPoolExecutor(8) as ex:
        queries = list(ex.map(ask, enumerate(picks)))
    _write(d, chunks, queries)


def main():
    client = OpenAI()
    rng = random.Random(SEED)
    for name, brief in DOMAINS.items():
        build(client, name, brief, rng)


if __name__ == "__main__":
    main()
