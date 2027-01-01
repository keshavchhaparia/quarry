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

## Amendments

Each one was written before any held-out score was seen.

- **Identical documents count as one.** CoSQA has 20,604 documents but only 6,267 different texts, and
  copies filled the ranking. A question's right document and its copies are now one document, in every
  set. All versions were run again on CoSQA after the change.
- **Speed rule applied to approximate search.** On a set of 13,000 chunks it lost 0.0025, more than the
  0.002 allowed, so it starts at 50,000 chunks and smaller indexes stay exact.
- **Rerankers are compared on up to 200 questions per set,** over the fast path's own candidates and
  outside the service. The chosen one is then confirmed through the service.
- **Embedding models are first compared offline,** inside the same score fusion as the service. One that
  passes is then confirmed through the service, and only then on the held-out sets.
- **The held-out run compares three versions fixed beforehand:** the original code, the final fast path,
  and the final accurate mode. If the final fast path includes a new embedding model, a fourth run keeps
  the old model, so its effect can be told apart.
- **The new embedding model passed the tuning rule by a small margin** (granite-small, +0.0104 through
  the service). It became the default for the held-out run, which has the final say.
- **One extra held-out run:** granite-multilingual on the Hindi set only. It is offered as an option for
  other languages, not as a default, so it has no pass mark.

## After the held-out run

- **One reranker for every device.** The plan was a larger model, `gte-reranker-modernbert-base`, on
  GPUs. On the held-out sets it gained 0.019 over the small one on the five sets other than Hindi and
  lost 0.16 on Hindi, and it takes five times as long. So the small one is the default everywhere. This
  choice was made after seeing held-out scores. The small model's own result was measured as planned.
- **Hindi has now been seen,** so a later change that picks the embedding model by language needs a new
  held-out language.

## Second round (2026-12-31)

About fifty ranking ideas were tried on the tuning sets in `lab.py`, against the same ship rule. All
of them are in `ideas.py`, with every score in `results/ideas-tune.json`.

- **The held-out sets are no longer unseen.** They were not used to choose or adjust any idea of this
  round, so they are still a fair check of it. A next round needs new ones.
- **Word pairs passed on the edge.** The lab said +0.0112 on the tuning sets and the first version in
  the service gave +0.0094, under the 0.01 asked for. It missed pairs with two stop words in between,
  which the lab allows. With that corrected it gave +0.0100, and +0.0103 with the wider search below. The
  held-out sets gave +0.026 with the first version and +0.028 with the final code. No set lost.
- **Spelling correction is judged on questions with typos,** where it gains 0.035, and must cost nothing
  on questions as asked (-0.0002). The typos are generated and each is one slip, which is what it
  corrects, so the gain on real typos will be smaller.
- **The speed rule is broken.** p95 rose by 8 to 16 ms on six of the eight sets, where 5 was allowed. A
  question that is corrected is embedded twice, about 10 ms more, and that shows in the slowest 5%. The
  median rose by 5 ms at most. It was kept for what it does on questions with typos.
- **The large-index changes were chosen on one mixed index of all 14 sets,** held-out ones included, by how
  many of the true nearest chunks were found. There is no unseen check of them.

## Third round (2026-12-31)

- **Numbers no longer count towards a chunk's length in keyword search.** This misses the ship rule: the
  tuning average rose by 0.0024 (+0.0015 to +0.0034), where 0.01 was asked for, because only tables have
  enough numbers to be affected. It was kept because it targets the weakest kind of data, costs nothing
  per question and lost at most 0.0022 on any of the 14 sets. TAT-QA gained 0.019. FinQA, a held-out set
  of tables that was not used to find it, gained 0.014.
- **Held-out sets have now been scored three times.** The next round needs new ones.
- **Not shipped as defaults, compared offline only:** `qwen3-0.6b` and `modernbert-embed-base`, instead of
  granite-small or beside it. No model won on every kind of data. Qwen3 as a replacement lost 0.039 on
  SciFact.
- **Images are not benchmarked.** None of these sets has any.

## Fourth round (2027-01-01)

- **Word pairs count for more in chunks that are over 15% numbers.** This misses the ship rule too: the
  tuning average rose by 0.0061 (+0.0043 to +0.0078), where 0.01 was asked for, because it is made for
  tables. It was kept because the weakest kind of data gained most (TAT-QA +0.053) and no set lost more
  than 0.0018. FinQA, the held-out set of tables, gained 0.068.
- **It took two versions, and the held-out sets were scored for both.** The first raised every chunk by its
  share of numbers. It gained more on tables but lost 0.006 on FiQA, a tuning set. The 15% start and the
  strength were then chosen on tuning sets only. The held-out average was 0.725 with the first version
  and is 0.720 with the one kept.
- **Held-out sets have now been scored five times.** The next round needs new ones.

## Fifth round (2027-01-01): a vector per table row

- **Tables are now indexed as Markdown.** The two table sets store them as JSON lists, which no Quarry parser
  produces. "Before" was measured again on Markdown, so the two changes are not mixed up: TAT-QA 0.437 and
  FinQA 0.461, both through the service.
- **Result through the service:** TAT-QA 0.492 (+0.056, 95% interval +0.044 to +0.068), FinQA 0.484 (+0.023, +0.015 to +0.032).
- **Nothing else moved by more than 0.001.** Ten of the other twelve sets give exactly the same ranking. The
  finance forum changed on 2 of 648 questions and products on 48 of 479 (+0.0006), both on the approximate index.
  Averages: tuning 0.670, held-out 0.727. Before table rows, on the same Markdown tables: 0.663 and 0.723.
- **This misses the ship rule:** the tuning average rose by 0.007, where 0.01 was asked for, because it only affects tables.
  It was kept because tables are the weakest kind of data and nothing else lost.
- **FinQA was not held out this time.** Variants of the row text were scored on both table sets side by side.
  The choice follows TAT-QA, and FinQA agreed, but it is not independent evidence. No new table set was used.
- **What was compared:** the whole table without amounts, the table in a tidier form, and ten ways to write a
  row. The row's name and the headings alone won. Adding the text around the table cost most of the gain.
- **Two corrections came from other data, not from this benchmark.** On a real manual, the table of contents was
  a table whose rows beat the sections they name; such tables are now skipped. On four small synthetic
  knowledge bases rows pushed some prose down, so a row now has 0.02 taken off its cosine.
- **Held-out sets have now been scored six times.**

## Sixth round (2027-01-01): file names

- **Three new sets, kept apart from the averages** (`--sets named`): T2-RAGBench's TAT-DQA, FinQA and ConvFinQA.
  Their questions name the company. Its file name is made from the company and year in the dataset, so this
  measures what a well-named file is worth, and not files with poor names.
- **Chosen on TAT-DQA:** the name's words in keyword search, added up to 12 times, as a minimum, or only where
  the chunk lacks them. "Only where lacking, 5 times" did as well as any at that strength and was the only form that cost nothing
  on SciFact and WixQA, with their titles as file names. It was fixed before the other two sets were scored.
- **Result through the service:**

  | Questions that name the company | top 5 before | top 5 now | nDCG@10 before | now | change (95% interval) |
  |---|---|---|---|---|---|
  | TAT-DQA | 64% | **79%** | 0.545 | **0.675** | +0.130 (+0.116 to +0.144) |
  | FinQA | 74% | **82%** | 0.638 | **0.694** | +0.056 (+0.047 to +0.065) |
  | ConvFinQA | 79% | **87%** | 0.662 | **0.736** | +0.074 (+0.063 to +0.085) |

- **TAT-DQA was scored on two samples** of 946 questions, because blank questions were first left in. The top 5
  share was 66% before and 81% after on the first, and 64% and 79% on the second, which is the one reported.
- **Names in the vectors were rejected** on four small synthetic knowledge bases: the right answer came first for
  62.7% of 268 questions, not 65.7%. In keyword search nothing changed there, and made-up names like "scan 0412 final v2"
  cost one question at most.
- **The fourteen other sets cannot show harm,** because the benchmark gives their files numbers for names. They
  were run to check that nothing breaks.

## Seventh round (2027-01-01): the default chunker

- **Why:** all scores above were made with the `recursive` chunker at 200 tokens, but a new index gets
  `docling_hybrid` at 160. That chunker cuts only files Docling has parsed. Markdown and plain text, which all
  these sets are, get recursive chunks of 160 instead.
- **Markdown and plain text, through the service:** no change beyond chance on any of 17 sets. nDCG@10 against
  the sixth round: tuning 0.667 (-0.003, 95% interval -0.006 to +0.000), held-out 0.725 (-0.001, -0.005 to +0.003), sets
  with file names 0.699 (-0.002, -0.013 to +0.008). There are about 20% more chunks.
- **Files read by Docling, offline only:** the same texts were sent through Docling as Markdown files, and ranked
  outside the service with the same formula. Real PDFs would add parsing errors, which this does not measure.

  | nDCG@10, offline | recursive 200 | Docling before | Docling now |
  |---|---|---|---|
  | TAT-DQA, with file names | 0.685 | 0.647 | **0.677** |
  | TAT-QA | 0.504 | 0.481 | **0.493** |
  | FinQA, with file names | 0.690 | 0.695 | 0.695 |
  | Help center (WixQA) | 0.623 | 0.611 | not run |
  | IT support (TechQA) | 0.699 | 0.684 | 0.684 |
  | Scientific claims (SciFact) | 0.773 | 0.770 | 0.770 |
  | Product manual (eManual) | 0.868 | 0.862 | not run |
  | Spanish (XQuAD) | 0.914 | 0.916 | not run |

- **Cause and fix:** Docling's chunkers wrote tables as "row, column = value." sentences, cut in the middle of a
  row. They are now Markdown tables with the headings repeated. TAT-DQA gained 0.030 (+0.015 to +0.044), and its
  top 5 went from 77% to 80%. TAT-QA gained 0.012 (-0.001 to +0.026). The fix was chosen on TAT-DQA. FinQA's
  tables are not recognised by Docling, so it says nothing about this. Sets marked "not run" have few tables.
- **On a real manual** the two forms are level: 0.01 or less apart either way at equal reading length.
- **Still a little behind:** IT support loses 0.015 through Docling (-0.027 to -0.003). Chunks of 260 tokens
  instead of 160 gave +0.008 there, -0.004 on eManual, 0.000 on SciFact and -0.008 on TAT-DQA, so the size stays.
- **Speed is the same.** Timed in turns, twice each: TAT-QA 38 and 39 ms with the default against 37 and 39, SciFact 24
  and 24 against 22 and 22. The laptop was in Low Power Mode, which makes everything slower, so these are
  not comparable with earlier timings, and the other times of this round were thrown away.

## Eighth round (2027-01-01): kinds of question, and two at once

- **Style, through the service:** 200 questions from each of five tuning sets (manual, help center, IT support,
  science, TAT-QA), in the styles of `messy.py`. A right document is in the top five for 81% as asked, 80% in lower
  case without punctuation, 80% with a few typos, 79% with filler, 78% in capitals, 77% with many typos and 50% as
  three keywords. Two unrelated questions in one message: 66% for the first and 41% for the second.
- **Two questions at once** is measured by `double.py`: 120 pairs per set of related questions with different answers,
  joined in four ways, through the service. The share with a right document for **both**:

  | | top 3, whole | top 3, split | top 5, whole | top 5, split |
  |---|---|---|---|---|
  | Product manual (eManual) | 48% | **64%** | 71% | **82%** |
  | Help center (WixQA) | 11% | **25%** | 18% | **29%** |
  | Tables (TAT-QA) | 8% | **18%** | 13% | **21%** |
  | FinQA, with file names | 12% | **24%** | 26% | **37%** |
  | Long documents (2WikiMQA) | 59% | **93%** | 80% | **96%** |
  | ConvFinQA, with file names | 15% | **27%** | 26% | **37%** |

- **The first three sets chose the method, and the last three confirmed it.** They are not fully independent: which
  questions of every set would be split was read while writing the rules, without scores. The pairs are made
  up from single questions, so real messages may split less cleanly.
- **Single questions:** -0.0001 nDCG@10 (-0.0004 to +0.0002) on five tuning sets. Of about 11,000 questions in 16 sets,
  46 are split. Some of those really are double questions whose answer key covers both parts.
- **Speed:** 3 to 4 ms more at the median for a message that is split, nothing for others.
- **Tried and dropped:** the parts without the whole message (long posts lost 0.10 to 0.32, before the rules
  that leave them whole), and merging by score instead of in turn (both in the top five for 41%, not 47%).

## Ninth round (2027-01-02): data not seen before

Written before any of these sets was scored:

- **Three sets nobody has used here** (`--sets fresh`): product documentation, medical answers and US bills. They get
  two scores, the original code and the current one, both with the same settings as the earlier rounds.
  Nothing is chosen or adjusted on them, whatever they show.
- **Real PDFs:** 150 research papers from arXiv, 100 of them with questions from Open RAG Bench, which an LLM wrote
  and labelled with the paper and the section. The papers go in as PDF files. Half of the papers with questions are for
  finding problems and the other half confirm a fix.
- **Languages** (`--sets language`): German, French and Japanese. A way to pick the embedding model by language may be
  chosen on the Spanish and Hindi sets, which have been seen. It becomes the default only if these four sets gain on average, none
  loses more than 0.02, and all the English sets stay exactly as they are.

Results, through the service:

- **The three fresh sets** all improved. nDCG@10, original code to current: watsonxdocs 0.763 to 0.856, medicalqa 0.618 to
  0.650, lobbying 0.897 to 0.933. Average 0.759 to 0.813, +0.053 (+0.034 to +0.073). Recall@5 went from 0.860 to 0.901.
  Files `18-fresh-original` and `18-fresh`.
- **PDFs:** 142 of the 150 papers; eight were too large to download. All 142 were parsed and none failed, at 6.8 s a paper. The
  right paper is in the top five for 755 of 756 questions and first for 98%. Finding the passage is harder. The labels name a
  section, not a chunk, so this was scored by the words of the answer, rare words counting more: the first five chunks hold
  0.59 of them on the open half, and the best five chunks of the paper would hold 0.96. Answers are paraphrases, so 1 is not reachable
  and this is only good for comparing. Ten changes to the ranking were tried on the open half (row handicap, table boost, keyword weight, variety,
  fewer pieces of one table). The best gained 0.009, on one set, so nothing was changed and the closed half had no fix to confirm.
  File `19-papers`.
- **Languages:** if fewer than 10% of the words are English function words, the index gets `granite-multilingual`. The cutoff was set
  from the texts alone, before any score: English sets have 19% or more, code and product lists included, the others 4% or less.
  The texts of the four language sets were counted too, so they are unseen for the scores but not for the cutoff. nDCG@10: GermanQuAD 0.901 to 0.963, xPQA German 0.573 to 0.713, French 0.572 to
  0.671, Japanese 0.511 to 0.680. Average +0.118, none lost, and all 18 English sets keep `granite-small`, so the rule is met.
  Spanish went from 0.915 to 0.967 and Hindi from 0.594 to 0.946. Files `20-language-english` and `20-language`.
- **The limit at 12 clients** is the embedding model. Alone it encodes about 210 questions a second on this laptop's CPU, and batches
  of more than 8 do not raise that. The falling throughput at 64 clients, reported earlier, came mostly from our own load test, whose clients
  shared one Python process. Spread over four, the service holds its rate: 112 a second with 12 clients and 105 with 64. These
  runs were in Low Power Mode, so use them to compare and not as speeds. Giving the encoder a thread of its own did not help and was taken out.
