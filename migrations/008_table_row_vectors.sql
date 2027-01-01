-- A chunk can have more than one vector: part 0 is the chunk, 1 and up are the rows of its table.
--
-- One vector for a whole table says what it is about, not which rows it has (ingest/table_rows.py).
-- Existing indexes keep working as they are; they get row vectors when they are rebuilt.
SET search_path TO quarry, public;

DO $$
DECLARE dim int;
BEGIN
  FOREACH dim IN ARRAY ARRAY[384, 768, 1024, 1536] LOOP
    CONTINUE WHEN EXISTS (
      SELECT 1 FROM information_schema.columns
      WHERE table_schema = 'quarry' AND table_name = 'chunk_vectors_' || dim AND column_name = 'part');
    EXECUTE format('ALTER TABLE chunk_vectors_%s ADD COLUMN part smallint NOT NULL DEFAULT 0, '
                   'DROP CONSTRAINT chunk_vectors_%s_pkey, ADD PRIMARY KEY (chunk_id, part)', dim, dim);
  END LOOP;
END $$;
