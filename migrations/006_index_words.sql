-- The words an index's text uses, as written, for correcting misspelt questions
-- (quarry/retrieval/spelling.py). Keyword postings hold word stems, which are not words to correct to.
CREATE TABLE IF NOT EXISTS index_words (
  index_id uuid NOT NULL REFERENCES indexes(id) ON DELETE CASCADE,
  word     text NOT NULL,
  seen     int  NOT NULL,
  PRIMARY KEY (index_id, word)
);

-- Longer runs of letters are encoded data, not words.
CREATE OR REPLACE FUNCTION build_index_words(target uuid)
RETURNS void LANGUAGE sql AS $$
  DELETE FROM index_words WHERE index_id = target;
  INSERT INTO index_words (index_id, word, seen)
  SELECT target, m.found[1], count(*)
  FROM chunks c, regexp_matches(lower(concat_ws(' ', c.heading, c.content)), '[[:alpha:]]+', 'g') AS m(found)
  WHERE c.index_id = target AND length(m.found[1]) <= 40
    AND NOT EXISTS (SELECT 1 FROM chunks child WHERE child.parent_id = c.id)
  GROUP BY m.found[1];
$$;
