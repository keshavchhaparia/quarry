"""Where should figure descriptions go: inline in the text, or as chunks of their own?

A local end-to-end run found inline descriptions level overall on the
171 questions on manual A (0.749 -> 0.743) but with 38 questions changing grade: diagram
questions improved, spec-table questions got worse, because the extra words moved chunk
boundaries. This compares, with the same retrieval and judge:

  plain    docling text, no figures                       (corpora/manual-a)
  inline   descriptions inline, as docling-figures does    (corpora/manual-a-fig)
  separate plain text chunks UNCHANGED + one chunk per figure (section heading + description)

    PYTHONPATH=. uv run --env-file <your env file> python experiments/ablation/figure_placement.py
"""
from __future__ import annotations

import json
import re

from build_corpora import CORPORA, chunk
from run import CONFIGS, run_config, score_sufficiency

FIG = re.compile(r"\[Figure (\d+): (.*?)\] <!-- figure:\d+ -->", re.S)
HEADING = re.compile(r"^#{1,6}\s+(.*)$", re.M)


def build_separate():
    d = CORPORA / "manual-a-figsep"
    d.mkdir(exist_ok=True)
    plain = json.loads((CORPORA / "manual-a" / "chunks.json").read_text())
    text = (CORPORA / "manual-a-fig" / "parsed.md").read_text()
    fig_chunks = []
    for m in FIG.finditer(text):
        headings = HEADING.findall(text[: m.start()])
        heading = headings[-1].strip() if headings else ""
        body = f"Figure: {m.group(2).strip()}"
        fig_chunks.append({"id": f"manual-a.pdf#fig{m.group(1)}", "source": "manual-a.pdf", "heading": heading,
                           "content": body, "text": f"{heading}\n\n{body}" if heading else body})
    (d / "chunks.json").write_text(json.dumps(plain + fig_chunks, indent=1))
    (d / "queries.json").write_text((CORPORA / "manual-a" / "queries.json").read_text())
    print(f"manual-a-figsep: {len(plain)} text chunks + {len(fig_chunks)} figure chunks")


def main():
    build_separate()
    out = {}
    for cfg in ("bge-small", "gte"):
        for corpus in ("manual-a", "manual-a-fig", "manual-a-figsep"):
            chunks, queries, rankings, _ = run_config(cfg, corpus)
            out[f"{cfg}/{corpus}"] = score_sufficiency(chunks, queries, rankings)
            print(cfg, corpus, out[f"{cfg}/{corpus}"], flush=True)
    (CORPORA.parent / "results" / "figure_placement.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    assert "bge-small" in CONFIGS
    main()
