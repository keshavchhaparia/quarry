# Benchmark protocol

Written on 2026-12-29, before any held-out set was opened.

## What is measured

Every set goes through the running service: documents are uploaded over HTTP, the worker parses,
chunks and embeds them, Postgres stores them, and `/v1/retrieve` answers the questions.

- **nDCG@10** over distinct documents, with the dataset's own grades. The main number.
- **recall@5** and **recall@10** over distinct documents.
- **p50 and p95** of the service's own timings, one request at a time, at the default `k`.
- An average gives every set the same weight, whatever its number of questions.
- Two runs are compared question by question. The 95% interval comes from 10,000 bootstrap
  resamples of the questions inside each set, then averaging over sets.

## Tuning sets and held-out sets

Choices are made on the `tune` sets only (`public_data.py`). The `heldout` sets are opened once, at the
end, with the choices fixed. They are of the same kinds as the hard tuning sets but from other sources.

Known beforehand: an earlier offline study scored gte-base with Postgres keyword ranking and with
BM25 on WixQA, FiQA, SciFact, eManual and TechQA. So a gain from BM25 on those sets is expected, and
only the held-out sets can confirm it.

Recorded before any held-out score was seen: a German set was planned as the non-English held-out
set, but its answer key is not in the same place as its text, so Hindi takes that role. It has the same
paragraphs as the Spanish tuning set, so it tests the language and script, not new content.

Sets with more than 1,000 questions use an even sample of them.

## Ship rule

**A quality change to the default (fast) path ships only if all of these hold on the tuning sets:**

1. nDCG@10 rises by at least 0.01 on average, and the 95% interval is above zero.
2. No set loses more than 0.02.
3. p95 rises by no more than 5 ms on any set.

**Then, on the held-out sets:** the average change is above zero, and no set loses more than 0.02.
If that fails, the change does not become the default.

**A speed change ships only if** nDCG@10 stays within 0.002 on every tuning set and p50 falls on the
largest set.

**The reranker is opt-in.** One is recommended only if it adds at least 0.03 on average over the fast
path with no set losing more than 0.02.

One change at a time. A change that fails is recorded and dropped.
