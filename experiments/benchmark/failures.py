"""Where retrieval fails, per kind of data.

    python failures.py [--sets tune] [--show SET]      after `rerankers.py score` saved the candidates

For each question, the best right document is either in the top 10, ranked 11 to 50 (found but ranked
too low, which a reranker could fix), or not in the top 50 at all (which only better embeddings,
keywords or chunks can fix). `--show` prints missed questions of one set, for reading, locally.
"""
from __future__ import annotations

import argparse

import public_data
from rerankers import candidates


def best_rank(row):
    """Rank of the first right document among distinct documents, or None."""
    ranked = [d for d in dict.fromkeys(d for h in row["hits"] for d in h["docs"]) if d not in row["exclude"]]
    return next((n for n, d in enumerate(ranked, 1) if d in row["gold"]), None)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sets", default="tune")
    parser.add_argument("--show")
    args = parser.parse_args()
    print("| set | kind | first | 2 to 10 | 11 to 50 | not found | words per question, found / not |")
    print("|---|---|---|---|---|---|---|")
    for name, rows in candidates(public_data.names(args.sets)).items():
        ranks = [best_rank(r) for r in rows]
        share = [sum(test(r) for r in ranks) / len(ranks) for test in (
            lambda r: r == 1, lambda r: bool(r) and 1 < r <= 10, lambda r: bool(r) and r > 10, lambda r: r is None)]
        words = [[len(r["text"].split()) for r, rank in zip(rows, ranks) if bool(rank) is found] for found in (True, False)]
        mean = [f"{sum(w) / len(w):.0f}" if w else "-" for w in words]
        print(f"| {name} | {public_data.SPECS[name].kind} | " + " | ".join(f"{s:.0%}" for s in share)
              + f" | {mean[0]} / {mean[1]} |")
        if name == args.show:
            for row, rank in zip(rows, ranks):
                if rank is None:
                    print("   ", row["text"][:160].replace("\n", " "))


if __name__ == "__main__":
    main()
