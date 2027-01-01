"""Metrics and paired comparisons. No models, no database: everything here is unit tested."""
from __future__ import annotations

import math

import numpy as np

METRICS = ("ndcg@10", "recall@5", "recall@10")
RESAMPLES = 10_000
SEED = 20261229


def score(ranked_docs: list[str], gold: dict[str, int], exclude=()) -> dict[str, float]:
    """`ranked_docs` is the document of each returned chunk, best first; documents may repeat.

    nDCG uses the official grade as linear gain, as trec_eval does.
    """
    distinct = [d for d in dict.fromkeys(ranked_docs) if d not in exclude]
    dcg = sum(gold.get(d, 0) / math.log2(i + 2) for i, d in enumerate(distinct[:10]))
    ideal = sum(g / math.log2(i + 2) for i, g in enumerate(sorted(gold.values(), reverse=True)[:10]))
    return {"ndcg@10": dcg / ideal,
            "recall@5": len(gold.keys() & set(distinct[:5])) / len(gold),
            "recall@10": len(gold.keys() & set(distinct[:10])) / len(gold)}


def mean_interval(per_set: list[np.ndarray]) -> tuple[float, float, float]:
    """Mean over sets of each set's mean, with a 95% bootstrap interval over questions.

    Each array holds one value per question: a score, or a paired difference between two runs.
    """
    rng = np.random.default_rng(SEED)
    total = np.zeros(RESAMPLES)
    for values in per_set:
        values = np.asarray(values, dtype=float)
        for start in range(0, RESAMPLES, 500):
            pick = rng.integers(0, len(values), size=(500, len(values)))
            total[start:start + 500] += values[pick].mean(axis=1)
    low, high = np.percentile(total / len(per_set), [2.5, 97.5])
    return float(np.mean([np.mean(v) for v in per_set])), float(low), float(high)


def percentiles(values) -> dict[str, float]:
    return {"p50": round(float(np.percentile(values, 50)), 1), "p95": round(float(np.percentile(values, 95)), 1)}
