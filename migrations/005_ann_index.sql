-- True when this index has its own approximate (HNSW) vector index; see quarry/ingest/ann.py.
ALTER TABLE indexes ADD COLUMN IF NOT EXISTS ann_index boolean NOT NULL DEFAULT false;
