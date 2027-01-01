-- Numbers no longer make a chunk look long to keyword search.
--
-- BM25 marks long chunks down, because a long text mentions many things. A table is long for another
-- reason: its amounts. Counting them pushed the right table below prose that used the same words.
-- Numbers are still searchable; they only stop counting towards length.
CREATE OR REPLACE FUNCTION build_keyword_postings(target uuid, k1 float8, b float8, max_postings int)
RETURNS void LANGUAGE sql AS $$
  DELETE FROM keyword_postings WHERE index_id = target;
  WITH words AS MATERIALIZED (
    SELECT c.id, t.lexeme AS term, cardinality(t.positions) AS tf
    FROM chunks c, unnest(keyword_terms(concat_ws(' ', c.heading, c.context, c.content))) t
    WHERE c.index_id = target
      AND NOT EXISTS (SELECT 1 FROM chunks child WHERE child.parent_id = c.id)
  ),
  lengths AS (
    SELECT id, coalesce(sum(tf) FILTER (WHERE term !~ '^[-+]?[0-9.,/%]+$'), 0)::float8 AS length
    FROM words GROUP BY id
  ),
  -- greatest(): an index of nothing but numbers would otherwise divide by zero.
  totals AS (SELECT count(*)::float8 AS chunks, greatest(avg(length), 1) AS mean_length FROM lengths),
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
