-- Keep vectors in the table row.
--
-- A 768-dimension vector is about 3 kB, over Postgres's 2 kB limit for inline values, so by
-- default each one sits in a side table and an exact scan does extra reads per chunk. PLAIN keeps
-- it in the row. This applies to rows written from now on: rebuild an index, or rewrite the table
-- (VACUUM FULL), to move vectors already stored.
ALTER TABLE chunk_vectors_384  ALTER COLUMN embedding SET STORAGE PLAIN;
ALTER TABLE chunk_vectors_768  ALTER COLUMN embedding SET STORAGE PLAIN;
ALTER TABLE chunk_vectors_1024 ALTER COLUMN embedding SET STORAGE PLAIN;
ALTER TABLE chunk_vectors_1536 ALTER COLUMN embedding SET STORAGE PLAIN;
