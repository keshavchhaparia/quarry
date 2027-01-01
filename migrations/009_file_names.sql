-- A document's file name is searchable.
--
-- A page of a report seldom says whose report it is, but its file is called "acme-corp_2019.pdf". So
-- each chunk also gets the words of its file's name that it does not have already, counted as if it
-- used them `name_mentions` times. A word it has is left alone: names often repeat the title, and
-- counting those words twice made results slightly worse. Existing indexes get this when rebuilt.

SET search_path TO quarry, public;

-- The words of a file name: no extension, and no "-" or "_", which Postgres would read as one long
-- word. A name without letters is a number somebody's system gave it, and says nothing.
CREATE OR REPLACE FUNCTION file_name_words(filename text) RETURNS text
LANGUAGE sql IMMUTABLE PARALLEL SAFE
AS $$
  SELECT CASE WHEN stem ~ '[[:alpha:]]' THEN regexp_replace(stem, '[^[:alnum:]]+', ' ', 'g') ELSE '' END
  FROM (SELECT regexp_replace(coalesce(filename, ''), '\.[[:alnum:]]{1,8}$', '') AS stem) name
$$;

-- As in 007, plus the file name. The version without `name_mentions` stays for older workers.
CREATE OR REPLACE FUNCTION build_keyword_postings(target uuid, k1 float8, b float8, max_postings int, name_mentions int)
RETURNS void LANGUAGE sql AS $$
  DELETE FROM keyword_postings WHERE index_id = target;
  WITH searched AS MATERIALIZED (
    SELECT c.id, keyword_terms(concat_ws(' ', c.heading, c.context, c.content)) AS text,
           keyword_terms(file_name_words(c.meta->>'filename')) AS name
    FROM chunks c
    WHERE c.index_id = target
      AND NOT EXISTS (SELECT 1 FROM chunks child WHERE child.parent_id = c.id)
  ),
  words AS MATERIALIZED (
    SELECT id, t.lexeme AS term, cardinality(t.positions) AS tf FROM searched, unnest(text) t
    UNION ALL
    SELECT id, n.lexeme, name_mentions FROM searched, unnest(ts_delete(name, tsvector_to_array(text))) n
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

-- Without the names, spelling correction would take one for a mistake and change it.
CREATE OR REPLACE FUNCTION build_index_words(target uuid)
RETURNS void LANGUAGE sql AS $$
  DELETE FROM index_words WHERE index_id = target;
  INSERT INTO index_words (index_id, word, seen)
  SELECT target, m.found[1], count(*)
  FROM chunks c, regexp_matches(lower(concat_ws(' ', c.heading, c.content, file_name_words(c.meta->>'filename'))),
                                '[[:alpha:]]+', 'g') AS m(found)
  WHERE c.index_id = target AND length(m.found[1]) <= 40
    AND NOT EXISTS (SELECT 1 FROM chunks child WHERE child.parent_id = c.id)
  GROUP BY m.found[1];
$$;
