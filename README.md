# Quarry
Technical report: https://keshavchhaparia.in/quarry

A self-hosted retrieval service for voice agents: upload documents, build **configurable
indexes** over them, and get the passages that answer a question back in tens of
milliseconds. API-only, no frontend.

Consumers reference a `kb_id` and get back chunks. Parsers, chunkers, enrichers and
embedders are swappable **adapters chosen per knowledge base**, because no single strategy
is right for every corpus. Every choice in the default pipeline was measured against the
alternatives, and the measurements are summarised below.

## Why a voice agent needs its own retrieval

A caller notices a pause of more than about a second, and speech-to-text, the language
model and the voice already use most of that. Retrieval gets roughly 100 ms. That budget
rules out the usual tools:

- **A hosted embedding API** costs ~115 ms per query on its own, plus someone else's p95,
  rate limits and outages. Quarry embeds in-process in ~10-35 ms.
- **A reranker** costs 300 ms or more for 10 candidates on CPU. Quarry's fast mode does without
  one. A chat agent, or a service with a GPU, can ask for the accurate mode, which adds it.
- **An approximate-nearest-neighbour index** gains nothing over a plain scan for a knowledge
  base of a few hundred chunks. Quarry builds one by itself, only for very large indexes.

Callers also ask about exact strings (an error code, a model number, a menu name) that
embeddings blur, so dense search alone is not enough.

## The one idea

**Documents and indexes are separate.**

A document is uploaded once. An **index** is one materialised configuration over a
collection's documents — a specific parser, chunker, embedder and retrieval config. A
collection holds **many** indexes, exactly one of which is **active**; `kb_id` resolves
through it.

That split buys three things that are otherwise impossible:

- **A/B experiments** — build two indexes over the same documents, query each directly
- **Zero-downtime migration** — build the new index alongside the old, verify, then swap
- **Per-KB strategy** — a scanned PDF manual and a Q&A text dump want different chunkers

## How a document becomes searchable

| Stage | What happens | Why |
|---|---|---|
| **Parse** | Docling (layout-aware, local models) for PDFs and office files, cheap parsers for markdown, text and HTML. OCR only on pages without a text layer | Naive PDF extraction kept 44-62% less of the real text and left navigation boilerplate in every chunk. Always-on OCR cost 2.2x the time for byte-identical output |
| **Images** | Each picture in a PDF or office file is saved, and linked from the chunk it stands beside. Icons are skipped | An agent can show the diagram along with the sentence about it. No model looks at the picture: it is found through the text around it and the labels printed in it, when the PDF holds them as text |
| **Chunk** | Recursive, structure-aware or fixed chunkers, packed to a target size. Each chunk keeps the heading path of its section | The headings are free context: a flat corpus without them scored 0.73 against 0.84 with them |
| **Enrich** | Optional parent-child (a chunk can expand to its whole section) and LLM contextual summaries | Both are measured per corpus, not assumed: contextual summaries scored lower than plain headings on a structured manual |
| **Embed** | Local sentence-transformer models (granite-small by default), micro-batched across callers | Scored above gte-base on public data in less than half the time, and no query leaves the deployment |
| **Store** | Postgres with pgvector, beside precomputed BM25 keyword scores. Originals and cached parses in object storage | One database for vectors, text, jobs and documents |

## How a query is answered

```
1. {"kb_id": ..., "query": ...}
2. Resolve the collection's ACTIVE index          the embedder and dimension come from it
3. Embed the query (micro-batched pool), and correct words no document has
4. One SQL statement:
     a. filter to this index's chunks             a btree lookup
     b. dense arm:   rank by cosine similarity, top 30 (exact; approximate above 50,000 vectors).
                     A chunk with a table also has a vector per row, and its nearest one counts
     c. keyword arm: rank by BM25, scored when the index was built, top 30
     d. put both arms on a 0 to 1 scale and add them
     e. raise candidates that hold the question's neighbouring words together
5. Optionally diversify (MMR) and expand parents
6. Accurate mode only: a cross-encoder reads the top candidates, and its order is blended in
7. Return the top k
```

Each hit carries two numbers: `score`, the fused score (only comparable within one response),
and `similarity`, the dense cosine (null for keyword-only hits), which is the one to set a
threshold on.

In the fused score, the keyword part is a share of the best score the question's words could
reach. A long, loosely worded question matches a small share anywhere and stays mostly semantic.
An error code that matches in full counts as much as the best dense hit. So one default weight
works across kinds of data, and `hybrid_weight` rarely needs setting (0 turns keywords off).

**Word pairs.** Separate words lose their order: "net income" is not any "net" and any "income". So a
candidate also gains when two neighbouring words of the question stand together in it, counted by how
rare they are. This reads only the candidates, so nothing more is stored and no index is rebuilt. Pairs
count for more in chunks that are over 15% numbers: tables of one kind share their words, and a row's
whole name ("deferred tax assets") is what tells them apart.

**Table rows.** One vector for a whole table says what it is about, not which rows it has. So each row also
gets a vector, made from its name and the column headings, without the amounts or the text around the table.
A chunk is ranked by whichever of its vectors is nearest to the question. Tables from every parser are written
as Markdown, with the headings repeated when a long one is cut. Tables of contents are skipped. There is nothing to set. An index built by an
older version gets row vectors when it is rebuilt.

**File names.** A page of a report seldom says whose report it is, but its file is called `acme-corp_2019.pdf`. So
the words of a document's file name can be found by keyword in all of its chunks. A word the chunk already has is
not counted again, and a name that is only a number is ignored. Upload files with names that say what they are.

**Spelling.** A word that no document has cannot match a keyword. If the documents use exactly one slip
away from it (a letter missing, added, changed or swapped), the question is searched with that word, and
the response says so in `corrected_query`. Words the documents know, words under five letters, and
words with capitals after the first letter are left alone. Turn it off with `"correct_spelling": false`, in an index's
`retrieval` config or in one request.

**Several questions at once.** "How do I reset it? Also, what does E6 mean?" has one vector between two topics, and
the second question often finds nothing. So the message and each question in it are searched, and their hits
are taken in turn. The response lists the `questions`, and its hits are then not in order of `score`. A message
stays whole when a later question leans on the first ("and how do I use it?"), or when it is mostly a
description. It recognises English questions only. Turn it off with `"split_questions": false`, in the same two places.

**Two modes.** *Fast* is the default and suits a voice turn. *Accurate* adds a reranker, and **it is
off unless you ask for it**: set `"rerank": true` in an index's `retrieval` config or in one
`/v1/retrieve` request. Until then the reranker model is neither downloaded nor loaded. To keep it off
for one request against an index that has it on, send `"rerank": false`.

## How it was evaluated

Retrieval comparisons are easy to get wrong in ways that pick the worse system. Two traps
shaped the method:

- **A golden set built on chunks can't compare chunkers.** Different chunkers produce
  different chunks, so a question-to-chunk mapping made for one is meaningless for another.
  Questions are instead anchored to **verbatim answer spans in the source text**, each
  verified to occur in the document. A strategy scores when any retrieved chunk contains
  the span.
- **Comparing at unequal chunk size measures size, not quality.** A chunker with 500-word
  chunks covers far more text per hit than one with 40-word chunks. Chunks are packed to a
  common size, keeping each chunker's own cut points, and quality is measured as
  **recall at a context budget**: retrieve in rank order until B words have accumulated,
  then ask whether the answer is there. One chunker had the second-best recall@1 and came
  fourth at the budget that matters.

The validation set is 171 human-written questions over a payment-terminal manual, graded
by an LLM against the verified answers. The manual and its questions are private and not in
this repository: the evaluation scripts take your own golden set
(`eval/goldensets/golden.jsonl`, one `{"id", "q", "a"}` per line). Experiments are factorial (enrichment x keyword
weight x k) and compared at matched context length, because more context alone raises
scores. The scripts are in `eval/` and `scripts/compare-indexes.py`; the ablations behind the defaults are in [`experiments/`](experiments/).

## Benchmark

How good is the ranking on different kinds of data, and how fast? Fourteen public datasets, about
285,000 chunks, go through the running service. The defaults were chosen on eight tuning sets. The six
held-out sets were not used to choose a setting, with one exception below. They were scored six times: after the first round of
changes, after word pairs and spelling correction, after numbers stopped counting towards length,
after each of two versions of the table boost, and with table rows. The exception is FinQA: while table rows
were being developed it was scored beside TAT-QA, so it is no longer an independent check for tables. "Before" is the code before the
work of December 2026. Every set was cut with the `recursive` chunker at 200 tokens. A new index gets
`docling_hybrid` at 160 by default, so all sets were run again with that, and no set changed by more than
chance: the tuning average is 0.667 instead of 0.670 and the held-out average 0.725 instead of 0.727. These
sets are Markdown and plain text. Files that Docling reads (PDF, office, HTML) are cut differently, and were
checked offline only: see [PROTOCOL.md](experiments/benchmark/PROTOCOL.md).

The score is nDCG@10, from 0 to 1. It is higher when the right documents are nearer the top.

| Held-out set | chunks | before | fast | accurate |
|---|---|---|---|---|
| Hindi (XQuAD) | 243 | 0.141 | 0.594 | 0.744 |
| Tables (FinQA) | 14,566 | 0.203 | 0.484 | 0.468, before table rows |
| Programming Q&A (StackOverflow) | 28,600 | 0.739 | 0.906 | 0.893 |
| Products (WANDS) | 89,456 | 0.766 | 0.755 | 0.774 |
| Long documents (2WikiMQA) | 11,642 | 0.914 | 0.989 | 0.995 |
| Meeting transcripts (QMSum) | 11,325 | 0.603 | 0.631 | 0.748 |
| **Average** | | **0.561** | **0.727** | **0.770** |

| Tuning set | chunks | before | fast | before, ms p50 / p95 | fast, ms | accurate on CPU, ms |
|---|---|---|---|---|---|---|
| Help center (WixQA) | 16,905 | 0.555 | 0.621 | 194 / 358 | 27 / 37 | 344 / 388 |
| Finance forum (FiQA) | 72,332 | 0.355 | 0.381 | 530 / 733 | 22 / 29 | 290 / 326 |
| Scientific claims (SciFact) | 8,163 | 0.726 | 0.771 | 119 / 167 | 20 / 31 | 422 / 500 |
| Product manual (eManual) | 299 | 0.838 | 0.870 | 33 / 43 | 14 / 16 | 258 / 284 |
| IT support notes (TechQA) | 12,171 | 0.565 | 0.698 | 386 / 1078 | 36 / 75 | 660 / 694 |
| Tables (TAT-QA) | 13,235 | 0.250 | 0.492 | 134 / 182 | 20 / 23 | 261 / 495 |
| Code (CoSQA) | 6,297 | 0.478 | 0.613 | 71 / 83 | 19 / 28 | 196 / 423 |
| Spanish (XQuAD) | 273 | 0.739 | 0.915 | 45 / 61 | 15 / 25 | 413 / 456 |
| **Average** | | **0.563** | **0.670** | | | |

Both language sets were scored with the English model in these tables. New indexes now pick the multilingual one,
which scores 0.946 on Hindi and 0.967 on Spanish.

The two table sets store tables as JSON lists. Until table rows were added they were indexed like that, and
the "before" and "accurate" columns still are. They are now written as Markdown first, which is what Quarry's
parsers produce. That alone moved TAT-QA from 0.430 to 0.437 and FinQA from 0.447 to 0.461. Table rows did the
rest, for 4 ms more per question on TAT-QA.

**Questions that name their document.** TAT-QA and FinQA seldom say which company a question is about, so many
tables fit it. [T2-RAGBench](https://huggingface.co/datasets/G4KMU/t2-ragbench) (CC BY 4.0) rewrote such questions
to name the company, and gives the company and year of each page, which we use as its file name. Top 5 is the share
of questions whose page is among the first five results. Through the service, fast mode:

| Questions that name the company | top 5 before | top 5 now | nDCG@10 before | now | change (95% interval) |
|---|---|---|---|---|---|
| TAT-DQA | 64% | **79%** | 0.545 | **0.675** | +0.130 (+0.116 to +0.144) |
| FinQA | 74% | **82%** | 0.638 | **0.694** | +0.056 (+0.047 to +0.065) |
| ConvFinQA | 79% | **87%** | 0.662 | **0.736** | +0.074 (+0.063 to +0.085) |

The method was chosen on TAT-DQA; the other two were scored once it was fixed. All three come from the same
reports as TAT-QA and FinQA, and an LLM rewrote the questions.

- **Fast mode** (the default, no reranker) went from 0.561 to 0.727 on the held-out sets: +0.165, 95% interval +0.156 to
  +0.175. Products are the only kind that lost, by 0.011, which is within the noise.
- **Accurate mode** was measured before word pairs and not since. It then added 0.091 (+0.085 to +0.098)
  on the held-out sets, and 0.038 on 200 questions from each tuning set (0.638 to 0.677). It uses `ettin-reranker-32m-v1`, a model small enough
  for a CPU. On an Apple GPU it takes about 0.15 s.
- **Times** are the service's own, one question at a time, on an Apple M5 laptop with 4 CPU threads.
  A server's CPU will differ, so measure there before relying on them.
- **Under load,** with clients that never pause between questions (WixQA, same laptop, fast mode):
  1 client 30 ms p50, 4 clients 40 ms, 12 clients 86 ms at 115 questions a second. That is about the most
  it answers here. The limit is the embedding model on the CPU, not the search: more callers need more API copies, with
  CPU of their own. Before: 216, 721 and 2,251 ms for
  1, 4 and 12 clients, at 6 questions a second at most.
- **While documents are parsed and an index is built,** p50 stays at 30 to 32 ms and p95 at 41 to 44 ms.
- **Typos:** with one typo in each question, correction adds 0.035 (+0.027 to +0.044) and changes nothing
  on clean questions. The typos were generated, so expect less on real ones. A corrected question is
  embedded twice, which costs it about 10 ms.
- **One large index:** all 14 sets in a single index of 285,100 chunks answer in 26 ms p50 and 96 ms p95.
  The approximate search scores 0.644 there and an exact one 0.649. Each set in its own index scores 0.682.

- **Data never used here before:** three sets opened once, at the end. Product documentation (watsonxdocs) went from 0.763 to 0.856,
  medical answers (medicalqa) from 0.618 to 0.650, and US bills (lobbying) from 0.897 to 0.933.
- **Real PDFs:** 142 research papers, all parsed without a failure, at 6.8 s each on the laptop's GPU. The right paper is in the
  top five for 755 of 756 questions. The best passage inside it is there for about 58%.
- **Other languages:** documents that are not in English now get a multilingual model by themselves. German questions went from
  0.901 to 0.963, and product questions in German, French and Japanese from 0.573, 0.572 and 0.511 to 0.713, 0.671 and 0.680.

**Where it still falls short**

| Kind of data | What happens | What helps |
|---|---|---|
| Two languages in one knowledge base | The model is chosen for the whole index. If 10% of the words are English function words, it gets the English one, and questions in the other language suffer: Hindi 0.594 instead of 0.946 | Name `granite-multilingual` as the index's embedder, or keep a knowledge base per language |
| Tables | Questions often leave out the company or the year, and rows look alike. The right table is in the top five for 65% of TAT-QA questions, offline. In 28 of 50 misses read by hand, another company's table there answered the question as worded | Name the company, product or report in the question and in the file name: top five for 79 to 87%, through the service. Or filter by it. Built in: word pairs (0.307 to 0.359 on TAT-QA), leaving numbers out of a chunk's length (to 0.377), counting pairs for more in tables (to 0.430), and a vector per row (to 0.492). The `qwen3-0.6b` embedder, offline: top five for 68%, but it is slow on a CPU |
| Forum questions | The question and the answer use different words. A fifth of the right answers are not in the first 50 | Accurate mode, a little |
| Long meeting transcripts | A question is about a whole meeting, and the index holds 200-token pieces of it | Accurate mode: 0.612 to 0.748, before word pairs |
| Short product searches | Keywords add little, and the new embedder is slightly worse than gte-base | Accurate mode: 0.750 to 0.774, before word pairs |
| Two questions in one message | They share the hits, and only English ones are told apart. Both are in the top five for 44% of pairs on three tuning sets and 56% on three others, against 34% and 44% before splitting | Ask one at a time, or ask for more hits |
| Bare keywords | Three words without a question find a right document in the top five for 50% of questions, against 81% for the full question | Send the whole question |
| Questions the documents do not answer | A `similarity` threshold that keeps 95% of real questions stops 85 to 100% of those on another topic, but only 6 to 15% of those on the right topic | Let the model that writes the answer say it does not know |

The rules are in [`experiments/benchmark/PROTOCOL.md`](experiments/benchmark/PROTOCOL.md), and
[`experiments/`](experiments/) shows how to run it with one command.

## Measured in production, before these changes

| What | Result |
|---|---|
| End-to-end retrieval, server side | **25.5 ms** p50, **41.5 ms** p95 |
| Caller-observed, in the same region | ~48-56 ms |
| Throughput with micro-batching | 58.5 queries/s at 12 concurrent callers, in production |
| Quality on 171 human-written questions | **0.83** at k=3, **0.91** at k=8 |
| Against a hosted voice platform's built-in knowledge base | 77.8% vs 75.2% of questions answered |
| Keyword arm off | 7 of 171 questions lost |

## Architecture

One codebase, **two deployments**, because ingestion and querying have opposite needs:

| role | |
|---|---|
| `query-api` | Stateless. Warm embedder, micro-batched across callers. Latency-critical. Scale on request volume. |
| `ingest-worker` | Parse, chunk, bulk-embed. Throughput-oriented. Scale on queue depth. |

They must not share a process: a job embedding 50,000 chunks saturates every core and
would push live retrieval from ~10 ms into the hundreds.

Postgres + pgvector for storage (and the durable job record), Redis for the queue, object
storage for originals and cached parses. Jobs are leased with a visibility timeout,
retried with exponential backoff, and reclaimed if a worker dies; every handler is
idempotent on the index config hash, so a retried job never doubles its work.

## Prerequisites

- **Python ≥3.11**
- **Postgres with pgvector extension enabled**
  - The extension must be created: `CREATE EXTENSION vector;`
- **Redis**
- **Disk/network** for first Hugging Face download of the default embedder `ibm-granite/granite-embedding-small-english-r2` (about 95 MB; cached after first run)
- **Optional: uv** (recommended) or pip

### Quick dependency setup

For local development, you can use Docker to get Postgres with pgvector and Redis running:

```bash
# Postgres with pgvector
docker run -d --name quarry-postgres \
  -e POSTGRES_PASSWORD=quarry -e POSTGRES_USER=quarry -e POSTGRES_DB=quarry \
  -p 5432:5432 \
  pgvector/pgvector:pg17

# Redis
docker run -d --name quarry-redis -p 6379:6379 redis:7-alpine
```

Then enable the pgvector extension:

```bash
docker exec -it quarry-postgres psql -U quarry -d quarry -c "CREATE EXTENSION IF NOT EXISTS vector;"
```

## Local setup

### 1. Clone and install

```bash
git clone https://github.com/keshavchhaparia/quarry.git
cd quarry

# With uv (recommended)
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -e .

# Or with pip
python3.11 -m venv .venv
.venv/bin/pip install -e .
```

### 2. Configure environment

Copy the example environment file and configure it:

```bash
cp .env.example .env
```

**Minimum required configuration for local development:**

```bash
# REQUIRED: unlock local-dev mode (allows local storage and weak tokens)
QUARRY_ENV=local

# REQUIRED: point at your Postgres instance with pgvector
QUARRY_DATABASE_URL=postgresql://quarry:quarry@localhost:5432/quarry
QUARRY_DB_SCHEMA=quarry

# REQUIRED: point at your Redis instance
QUARRY_REDIS_URL=redis://localhost:6379/0

# For single-process testing, local storage is OK
QUARRY_STORAGE_BACKEND=local
QUARRY_STORAGE_LOCAL_PATH=./.data/objects

# For multi-process (api + worker), use postgres backend so they share storage
# QUARRY_STORAGE_BACKEND=postgres
```

See [Environment variables](#environment-variables) below for complete documentation.

### 3. Run database migrations

```bash
.venv/bin/python -m quarry.cli migrate
```

This creates the schema and all required tables.

### 4. Start the services

Quarry runs as **two processes**: the query API and the ingest worker. Start both in separate terminals:

**Terminal 1: Query API** (port 8080)

```bash
.venv/bin/python -m quarry.cli serve
```

**Terminal 2: Ingest worker**

```bash
.venv/bin/python -m quarry.cli worker
```

Both expose health endpoints on port 8080 by default:
- `GET /health` — overall service health (DB, Redis, embedder readiness)
- `GET /ready` — same as `/health` (for Railway healthcheck compatibility)
- `GET /live` — always 200 while the process is up

### 5. Smoke test

Run the end-to-end test script to verify everything works:

```bash
.venv/bin/python scripts/e2e.py
```

This creates a collection, uploads documents, builds two indexes with different configs,
activates one, and runs retrieval queries against both.

## Calling the API

### Authentication

**Local development (`QUARRY_ENV=local`):**
- Uses weak default token: `Bearer dev-token`
- Can be overridden by setting `QUARRY_API_TOKENS` in `.env`

**Production:**
- Requires `QUARRY_API_TOKENS` set to a comma-separated list of tokens (boot refuses empty/dev-token)
- Requires `QUARRY_ANSWER_TOKEN` for the `/answer` endpoint (voice platforms' custom actions cannot send Authorization headers)

### Example: Create collection and retrieve

```bash
# Create a collection
curl -X POST http://localhost:8080/v1/collections \
  -H "Authorization: Bearer dev-token" \
  -H "Content-Type: application/json" \
  -d '{"name": "My Docs", "slug": "my-docs"}'
# Returns: {"id": "<kb_id>", ...}

# Upload documents (async, returns job IDs)
curl -X POST http://localhost:8080/v1/collections/<kb_id>/documents \
  -H "Authorization: Bearer dev-token" \
  -F "files=@doc1.pdf" \
  -F "files=@doc2.md"

# Build an index with a config
curl -X POST http://localhost:8080/v1/collections/<kb_id>/indexes \
  -H "Authorization: Bearer dev-token" \
  -H "Content-Type: application/json" \
  -d '{
    "name": "Default index",
    "config": {
      "parser": {"name": "docling", "params": {"ocr": "auto"}},
      "chunker": {"name": "docling_hybrid", "params": {"max_tokens": 160}},
      "embedder": {"name": "granite-small"},
      "enrich": {"parent_child": false, "contextual": false},
      "retrieval": {"hybrid_weight": 0.25, "k": 4}
    },
    "activate_when_ready": true
  }'
# Returns: {"id": "<index_id>", "job_id": "<job_id>", ...}

# Check build status
curl http://localhost:8080/v1/indexes/<index_id> \
  -H "Authorization: Bearer dev-token"

# Retrieve chunks
curl -X POST http://localhost:8080/v1/retrieve \
  -H "Authorization: Bearer dev-token" \
  -H "Content-Type: application/json" \
  -d '{"kb_id": "<kb_id>", "query": "your question", "k": 4}'
```

## API reference

| Endpoint | Does |
|---|---|
| `POST /v1/collections` | create a KB; returns the `kb_id` consumers use |
| `POST /v1/collections/{id}/documents` | upload (202, async); returns job ids |
| `POST /v1/collections/{id}/indexes` | build an index with a config (async, idempotent on config hash) |
| `GET  /v1/indexes/{id}` | build status, chunk count, errors |
| `POST /v1/collections/{id}/activate` | atomic active-index swap |
| `POST /v1/retrieve` | `{kb_id, query, k}` → chunks (hot path). Each hit has `score` (fused; compare within one response) and `similarity` (dense cosine, null for keyword-only hits — the one to threshold on) |
| `POST /v1/retrieve` with `rerank: true` | accurate mode for this request (off by default). Hits also carry `rerank_score`, and are in the final order |
| `POST /v1/retrieve` with `index_id` | query a **specific** index — how A/B and evaluation work |
| `POST /v1/retrieve` with `split_questions: false` | search a message with several questions only as a whole. Otherwise `questions` in the response lists those searched one by one, or null |
| `POST /v1/retrieve` with `correct_spelling: false` | search the question exactly as typed. Otherwise `corrected_query` in the response holds the corrected question, or null |
| `GET  /v1/documents/{id}/figures/{n}` | an image from a document, as PNG. Hits (and `/answer` results) link to it: `meta.figures` is a list of `{n, page, width, height, caption, text, url}`. Needs the bearer token |
| `GET  /v1/collections/{id}/quality` | ingestion report: empty sources, duplicates, extraction ratio |
| `GET  /v1/adapters` | what this deployment can do |
| `GET  /health` | DB reachability + embedder batching stats |
| `POST /answer` | custom-action endpoint for voice-agent platforms; tolerates any payload shape (requires `?t=<QUARRY_ANSWER_TOKEN>`) |

## Index config

Everything is data, which is what makes strategies swappable per KB:

```json
{
  "parser":    {"name": "docling", "params": {"ocr": "auto"}},
  "chunker":   {"name": "docling_hybrid", "params": {"max_tokens": 160}},
  "enrich":    {"parent_child": false, "contextual": false},
  "embedder":  {"name": "granite-small"},
  "retrieval": {"hybrid_weight": 0.25, "k": 4, "candidates": 30, "expand_parents": true}
}
```

`retrieval` also takes `"rerank": true` (accurate mode, off by default), `"mmr_lambda"` (below 1 for
more varied results, 1 by default) `"correct_spelling": false` (on by default), and `"split_questions": false` (on by default).

**Available adapters:**

- **Parsers:** `docling`, `markdown`, `plaintext`, `html_strip`
- **Chunkers:** `docling_hybrid`, `docling_hierarchical`, `recursive`, `sentence`, `fixed`
- **Embedders:**
  - `granite-small` (384 dim, local Sentence Transformer, the default, for documents in English)
  - `granite-multilingual` (384 dim, local Sentence Transformer; chosen by itself for documents in other languages, unless the index names an embedder)
  - `gte-base` (768 dim, local Sentence Transformer, the default until December 2026)
  - `bge-small` (384 dim, local Sentence Transformer)
  - `qwen3-0.6b` (1024 dim, local Sentence Transformer; best on tables and code, but slow on a CPU)
  - `openai-3-small` (1536 dim, requires `OPENAI_API_KEY`)
  - `tei-gte-base`, `tei-qwen3` (TEI server; requires `QUARRY_TEI_URL`)

## Environment variables

All configuration is environment-driven. See [`.env.example`](.env.example) for the canonical commented reference.

### Core

| Variable | Default | Description |
|---|---|---|
| `QUARRY_ENV` | `production` | Environment name. **Set to `local` to unlock local-dev mode** (allows local storage backend and weak tokens). Can also be `QUARRY_PROFILE=local`. |
| `QUARRY_DATABASE_URL` | `postgresql://localhost:5432/quarry` | Postgres connection string. **Must have pgvector extension enabled.** |
| `QUARRY_DB_SCHEMA` | `quarry` | Schema name for isolation (useful when sharing a Postgres instance). |
| `QUARRY_DB_POOL_SIZE` | `10` | Connection pool size (12 for api, 6 for worker on Railway). |
| `QUARRY_REDIS_URL` | `redis://localhost:6379/0` | Redis connection string for job queue. |

### Storage

| Variable | Default | Description |
|---|---|---|
| `QUARRY_STORAGE_BACKEND` | `local` | Where to store uploaded documents and cached parses. Options: `local` (dev only, single process), `postgres` (shared, durable, **required for production**), `s3`. |
| `QUARRY_STORAGE_LOCAL_PATH` | `./.data/objects` | Path for local storage (only when `backend=local`). |
| `QUARRY_S3_BUCKET` | — | S3 bucket name (only when `backend=s3`). AWS credentials via standard boto3 env vars. |
| `QUARRY_S3_ENDPOINT` | — | Custom S3 endpoint (e.g., MinIO, R2). |
| `QUARRY_S3_REGION` | — | S3 region. |

### Queue

| Variable | Default | Description |
|---|---|---|
| `QUARRY_QUEUE_VISIBILITY_TIMEOUT_S` | `1800` | Seconds before an in-flight lease expires and can be reclaimed by another worker. |
| `QUARRY_QUEUE_MAX_ATTEMPTS` | `5` | Max retry attempts before a job is marked permanently failed. |

### Embedding

| Variable | Default | Description |
|---|---|---|
| `QUARRY_DEFAULT_EMBEDDER` | `granite-small` | Embedder for new indexes that name none. An existing index keeps the one it was built with. |
| `QUARRY_MULTILINGUAL_EMBEDDER` | `granite-multilingual` | Used instead when the index names no embedder, the default reads only English, and the documents are not in English. Empty turns this off. The API loads it at the first question that needs it, about a second once, and at start if an active index uses it. |
| `QUARRY_EMBED_BATCH_WINDOW_MS` | `0` | Extra wait before each batch of questions. Questions that arrive during an encode already share the next batch, so a wait only slows a quiet service. |
| `QUARRY_EMBED_MAX_BATCH` | `32` | Max batch size for micro-batching. |
| `QUARRY_EMBED_DEVICE` | `cpu` | Where local embedders run: `cpu`, `cuda` or `mps`. |
| `QUARRY_EMBED_WARM_ON_BOOT` | `true` | Load embedder on startup (recommended for api, `false` for worker). |
| `QUARRY_READY_EMBEDDER_CACHE_S` | `45` | Embedder readiness probe cache TTL (30–60s, clamped). |
| `QUARRY_TEI_URL` | — | Text Embeddings Inference server URL (optional override for `gte-base`). |
| `QUARRY_TEI_TIMEOUT` | — | TEI request timeout in seconds. |
| `QUARRY_TORCH_THREADS` | — | PyTorch thread pool size (auto-detected if unset; **Railway: cap at 8** to avoid thread explosion in small cgroups). |
| `OMP_NUM_THREADS` | — | OpenMP thread count (Railway: set to 8). |
| `MKL_NUM_THREADS` | — | MKL thread count (Railway: set to 8). |

### Search

| Variable | Default | Description |
|---|---|---|
| `QUARRY_KEYWORD_K1` | `1.5` | BM25: how fast repeating a word stops adding to a chunk's score. Applied when an index is built. |
| `QUARRY_FIGURE_SCALE` | `2.0` | Images in a PDF are drawn at 72 dpi times this. |
| `QUARRY_FIGURE_MIN_PX` | `128` | Images whose shorter side is below this, in saved pixels, are treated as icons and skipped. |
| `QUARRY_FIGURE_MAX_PX` | `2000` | Images with a longer side above this are scaled down. |
| `QUARRY_FIGURE_MAX_TEXT` | `1000` | Characters of printed labels kept per image. |
| `QUARRY_KEYWORD_B` | `0.75` | BM25: how much long chunks are marked down. Numbers do not count towards length, or every table would look long. Applied when an index is built. |
| `QUARRY_KEYWORD_MAX_POSTINGS` | `2000` | Chunks kept per word, best first. Bounds the cost of a common word at any index size. |
| `QUARRY_KEYWORD_NAME_MENTIONS` | `5` | A chunk gets each word of its file's name that it lacks, counted this many times. Applied when an index is built. |
| `QUARRY_ANN_MIN_CHUNKS` | `50000` | An index with at least this many vectors (one per chunk, and one per table row) gets an approximate (HNSW) vector index when it is built. Smaller ones are searched exactly. |
| `QUARRY_SPELLING_MIN_LENGTH` | `5` | Shorter words are never corrected. |
| `QUARRY_SPELLING_MIN_SEEN` | `5` | A correction must appear at least this often in the index. |
| `QUARRY_ANN_EF_SEARCH` | `400` | How widely a question searches the approximate index. Higher is closer to exact, and slower. |
| `QUARRY_ANN_BUILD_MEMORY` | `512MB` | Postgres memory (`maintenance_work_mem`) for building it. |

### Reranking (accurate mode)

| Variable | Default | Description |
|---|---|---|
| `QUARRY_RERANK_MODEL` | `cross-encoder/ettin-reranker-32m-v1` | Cross-encoder used when an index or a request sets `rerank`. On a GPU and English text, `Alibaba-NLP/gte-reranker-modernbert-base` ranks a little better and takes five times as long. |
| `QUARRY_RERANK_DEVICE` | `cpu` | `cpu`, `cuda` or `mps`. |
| `QUARRY_RERANK_POOL` | `20` | How many top candidates it reads. Its order counts twice as much as the first stage's. |
| `QUARRY_RERANK_MAX_LENGTH` | `512` | Tokens per question and candidate. |
| `QUARRY_RERANK_WARM_ON_BOOT` | `false` | Load it at boot, so the first request that asks for it does not wait. Costs memory. |

### API

| Variable | Default | Description |
|---|---|---|
| `QUARRY_API_TOKENS` | `""` | Comma-separated bearer tokens for `/v1/*` endpoints. **Empty or `dev-token` refused outside local profile.** |
| `QUARRY_ANSWER_TOKEN` | `""` | Shared secret for `/answer?t=<token>` (the voice-agent endpoint). **Required outside local profile.** |
| `QUARRY_LOG_LEVEL` | `INFO` | Log level (`DEBUG`, `INFO`, `WARNING`, `ERROR`). |

### Role dispatch (Railway)

| Variable | Default | Description |
|---|---|---|
| `QUARRY_ROLE` | — | **Required on Railway.** Must be `api` or `worker`. `scripts/start.sh` dispatches on this; no default (prevents accidental double-api). |

### Optional

| Variable | Description |
|---|---|
| `OPENAI_API_KEY` | Required for `openai-3-small` embedder and contextual enrichment. |
| `PORT` | HTTP port for api/worker health endpoints (default `8080`; Railway sets this automatically). |

## Deploying on Railway

Quarry is designed to run as **two Railway services** from the same GitHub repository,
differentiated only by the `QUARRY_ROLE` environment variable.

### Prerequisites

- Railway account
- GitHub repository (fork or clone `keshavchhaparia/quarry`)
- Railway CLI installed: `npm i -g @railway/cli` (optional but recommended)

### Setup

1. **Create two services in Railway:**
   - `quarry-api` — public, handles queries
   - `quarry-worker` — private, handles ingestion

2. **Add Postgres and Redis plugins** (shared by both services):
   - Postgres: ensure pgvector extension is enabled
   - Redis: default config is fine

3. **Link both services to the same GitHub repo** with auto-deploy enabled

4. **Run the configuration script:**

   ```bash
   # From your local repo, with Railway CLI authenticated
   scripts/configure-railway.sh
   ```

   This script:
   - Mints secure tokens and saves them to `.env.railway` (gitignored)
   - Configures shared environment variables (database, redis, storage backend)
   - Sets role-specific variables (`QUARRY_ROLE`, pool sizes, warm-on-boot)
   - Caps PyTorch threads to 8 (critical for small Railway boxes; uncapped = 1,796 ms vs 31 ms)

5. **Add a public domain to `quarry-api`** in the Railway dashboard

6. **For a voice-agent platform's custom action**, use the URL shape:
   ```
   https://<quarry-api-domain>/answer?t=<QUARRY_ANSWER_TOKEN>
   ```
   (Find `QUARRY_ANSWER_TOKEN` in `.env.railway` after running `configure-railway.sh`)

### How Railway dispatch works

Both services run the **same Docker image** to prevent chunker/embedder code drift.
`scripts/start.sh` dispatches by `QUARRY_ROLE`:

```bash
if [ "$QUARRY_ROLE" = "api" ]; then
  exec python -m uvicorn quarry.api.app:app --host 0.0.0.0 --port "$PORT"
elif [ "$QUARRY_ROLE" = "worker" ]; then
  exec python -m quarry.cli worker
fi
```

There is **no default role** — unset is a hard failure to prevent silent misconfiguration
(e.g., deploying a second API when you meant to deploy a worker).

### Boot guards

Outside local profile, Quarry **refuses to boot** if:
- `QUARRY_STORAGE_BACKEND` is `local` or unknown/typo (ephemeral, unshared)
- `QUARRY_API_TOKENS` is empty, `dev-token`, or unset (api role only)
- `QUARRY_ANSWER_TOKEN` is empty/unset (api role only)
- `QUARRY_ENV=local` when `RAILWAY_ENVIRONMENT` is set (forbidden conflict)

These are fail-safe guards learned from production incidents.

## Upgrading from a version before December 2026

`python -m quarry.cli migrate` does the database part, and `scripts/start.sh` runs it at every start.

- **The first run takes longer.** It computes keyword scores and a word list for every existing index. A second
  service starting at the same time waits for the first. On a laptop with an M5, 285,100 chunks took 67 to 69 seconds
  and grew from 1.9 to 2.2 GB, while searches in the old form kept answering (5 ms p95). Cut off after 30 seconds
  and started again, it finished with the same result. Your server will differ, so try it on a copy first.
- **Upgrade the API and the worker together.** An index built by an old worker after the migration
  has no keyword scores, so only semantic search finds anything in it until `migrate` runs again.
- **A large index is shuffled when it is built.** From 50,000 chunks its vectors are stored again in random
  order, so the table needs room for a second copy until Postgres vacuums it. An index that already has
  an approximate index keeps it as it is; rebuild it to gain from this.
- **Existing indexes keep their embedder.** Only new ones use `granite-small`. The API loads the
  default embedder and those of all active indexes, so it can hold two models in memory for a while.
  On Railway, run `scripts/configure-railway.sh` again: it sets the new default, and an old value stored there would win.
- **Set similarity thresholds again after rebuilding an index with another embedder.** Cosine values
  differ between models.
- **`score` has a new scale.** Use `similarity` for thresholds.
- **Look for indexes that store `hybrid_weight` 0.5.** It now counts keywords twice as much as the
  default of 0.25.
- **Questions for `qwen3-0.6b` now carry the instruction the model expects.** Rankings improve and stored
  vectors stay valid, but `similarity` values change, so check any threshold on such an index.
- **`similarity` can be higher for chunks with a table** once an index has table rows: it is then the nearest
  row's cosine, less 0.02.
- **To get images, table rows and searchable file names, build a new index.** Images also need the file uploaded
  again: an unchanged file is parsed again if an older version parsed it.
- **The reranker stays off.** Upgrading does not turn it on.
- **Going back:** the older code runs on the new schema. But it returns a chunk more than once from an
  index that has table rows, so go back to an index built before the upgrade as well. It cannot search an index built with `granite-small`, so keep the old index until you are sure.

## Decisions carried in from measurement

These are measured, not assumed, with the method above.

- **Exact search until 50,000 chunks, then an ANN index per Quarry index.** On 72,000 chunks a
  partial HNSW index took the vector search from 68 ms to 7 ms and nDCG@10 fell by 0.0016. At
  13,000 chunks it lost 0.0025 to save 6 ms, so small indexes stay exact. The vectors are stored in
  random order first. Built topic by topic, the 285,100-chunk index scored 0.624 instead of 0.644,
  because some questions got stuck in the wrong topic. A question with a
  metadata filter is always exact.
- **BM25, not Postgres's own text ranking.** `ts_rank_cd` ignores how rare a word is, and adding it
  made results worse than dense search alone on public data. See [Benchmark](#benchmark).
- **Add scores, not ranks.** Reciprocal Rank Fusion counts a poor keyword match in first place as
  much as a perfect one. Adding scaled scores gained another 0.015 nDCG@10.
- **Micro-batch the embedder, never thread it.** 8 threads gave *zero* extra throughput
  and pushed p50 from 13 ms to 109 ms. Batch-8 gives 733 q/s.
- **The reranker is opt-in and never decides alone.** On CPU it adds 0.2 to 0.6 s, far more than a
  voice turn allows. Its order counts twice the first stage's: with that blend no kind of data lost
  more than 0.012 nDCG@10, while two of the four rerankers tried made results worse on their own.
- **granite-small instead of gte-base.** Half the vector size, 9 ms per question against 21 ms, and
  slightly better on average. An index keeps the embedder it was built with.
- **Local embedder, not an API.** 9.6 ms vs ~115 ms us-east equivalent, without inheriting
  someone else's p95, rate limits and outages.
- **OCR off unless needed.** Byte-identical output at 7.4 s vs 16.6 s on a text-layer PDF.
- **Pool connections, with health checks.** Cold connect: 32 ms internal, 571 ms external.

## What was tried across eight corpora

These are older, private comparisons, made before the public [benchmark](#benchmark). The benchmark
decides where the two disagree. They used eight corpora of different kinds: two real payment-terminal knowledge bases, the same manual with its figures described, a
fictional support KB, and four generated companies' KBs, each in its own document style. A choice
is judged on the average and on the worst corpus, so no single knowledge base decides it. The
code and aggregate results are in [`experiments/`](experiments/).

- **More corpora changed the winner.** On two corpora BM25 alone won clearly. Across all of them
  it came last (0.686 against 0.804 for dense), because it fails on paraphrase ("get my money
  back" against "refund").
- **Equal-ish fusion of ranks hurt on average** (0.791 against 0.804 for dense alone). Adding scores
  instead of ranks removed the problem.
- **A small embedder is enough.** bge-small scored 0.798 against gte-base's 0.804, with a better
  worst case, at an eighth of the query latency.
- **Rejected:** learned sparse search (SPLADE alone 0.777; fused with dense it only matched dense),
  MMR diversity (0.777: near-duplicate chunks are usually the answer repeated) and, on a
  structured manual, LLM contextual summaries (below plain headings).
- **A reranker helped most here**: bge-reranker-base over the top 10 lifted the average from 0.79 to
  0.85 and the worst corpus from 0.63 to 0.73. On the public [benchmark](#benchmark), over a better
  first stage, that model no longer helped, and two others did.
- **Chunking: raise k, don't change the chunker.** Recursive 200-token chunks with the heading
  path scored best at 3 hits (0.787). The only variant that beat them, parent-child by size
  (0.820), did it by returning 1.8x the text; the same chunks at k=5 scored 0.833 for a similar
  budget.
- **Figures go inline.** Describing each figure with a vision model at parse time lifted manual
  questions from 0.673 to 0.725. Kept as separate chunks the descriptions scored 0.643: a
  figure-only chunk matches a diagram question's words and carries no answer.
- **An idle service is slow on its first query.** After 15-30 s with no traffic, embedding one
  query went from about 56 ms to 230-1,000 ms on a Linux CPU host. A low-traffic voice service
  pays this on its first query after a pause.

## Gotchas worth not rediscovering

- **Parser choice constrains chunker capability.** `docling_hybrid` needs a
  `DoclingDocument`, which only files parsed by Docling have (PDF, office files, HTML). Markdown and plain text get
  recursive chunks of the same size instead. Structure-aware chunking requires a structure-aware parser.
- **Docling's chunkers write a table as sentences** ("row, column = value.") unless told otherwise, and cut
  them in the middle of a row. Quarry asks for Markdown: see `quarry/adapters/chunkers/docling_hybrid.py`.
- **Never route markdown/plain text through Docling** — it loads layout models and took
  72 s on an 8 KB markdown file. `PARSER_PREFERENCE` is cheapest-capable-first.
- **pgvector wants `[1,2,3]`**, not the Postgres array `{1,2,3}` psycopg produces from a list.
- **redis-py `socket_timeout` must exceed the blocking-pop timeout**, or the worker dies on
  an idle queue.

## Rights

© 2026 Keshav Chhaparia. All rights reserved. This code is shared publicly for review only. No permission is granted to use, copy, modify, or distribute it.
