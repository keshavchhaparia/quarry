-- BM25 keyword search.
--
-- Postgres's own ts_rank_cd counts matches and ignores how rare a word is, so a chunk repeating
-- "page" outranks the one chunk that has the error code. BM25 needs collection-wide counts, and an
-- index never changes after it is built, so each chunk's score for each of its words is computed
-- once, at build time. A query then only adds up the scores of its own words.
--
-- One row per word: the chunks that contain it and their scores, best first. Only the best
-- `max_postings` are kept, which bounds the work a common word can cause at any index size.
CREATE TABLE IF NOT EXISTS keyword_postings (
  index_id  uuid     NOT NULL REFERENCES indexes(id) ON DELETE CASCADE,
  term      text     NOT NULL,
  chunk_ids bigint[] NOT NULL,
  scores    real[]   NOT NULL,
  PRIMARY KEY (index_id, term)
);

-- The words of a text, the same way for chunks and for questions.
CREATE OR REPLACE FUNCTION keyword_terms(body text) RETURNS tsvector
LANGUAGE sql IMMUTABLE PARALLEL SAFE
AS $$ SELECT to_tsvector('english', body) $$;

-- Searchable text is what the embedder sees: heading, context and content. Parent chunks are
-- stored but not searched, so they are left out.
CREATE OR REPLACE FUNCTION build_keyword_postings(target uuid, k1 float8, b float8, max_postings int)
RETURNS void LANGUAGE sql AS $$
  DELETE FROM keyword_postings WHERE index_id = target;
  WITH words AS MATERIALIZED (
    SELECT c.id, t.lexeme AS term, cardinality(t.positions) AS tf
    FROM chunks c, unnest(keyword_terms(concat_ws(' ', c.heading, c.context, c.content))) t
    WHERE c.index_id = target
      AND NOT EXISTS (SELECT 1 FROM chunks child WHERE child.parent_id = c.id)
  ),
  lengths AS (SELECT id, sum(tf)::float8 AS length FROM words GROUP BY id),
  totals AS (SELECT count(*)::float8 AS chunks, avg(length) AS mean_length FROM lengths),
  document_frequency AS (SELECT term, count(*)::float8 AS df FROM words GROUP BY term),
  scored AS (
    SELECT w.term, w.id,
           ln(1 + (t.chunks - d.df + 0.5) / (d.df + 0.5))
             * w.tf * (k1 + 1) / (w.tf + k1 * (1 - b + b * l.length / t.mean_length)) AS score
    FROM words w JOIN lengths l USING (id) JOIN document_frequency d USING (term), totals t
  ),
  ranked AS (
    SELECT *, row_number() OVER (PARTITION BY term ORDER BY score DESC, id) AS position FROM scored
  )
  INSERT INTO keyword_postings (index_id, term, chunk_ids, scores)
  SELECT target, term, array_agg(id ORDER BY position), array_agg(score::real ORDER BY position)
  FROM ranked WHERE position <= max_postings GROUP BY term;
$$;
