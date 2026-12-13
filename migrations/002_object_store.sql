-- Durable, shared object storage.
--
-- The `local` backend writes to the container filesystem. With no volume attached that is
-- EPHEMERAL, and with two services (api + worker) it is not even shared -- a document
-- uploaded through the API was never readable by the worker. Both failure modes were live:
-- the source PDFs were lost on a deploy, and re-indexing in production failed with
-- "No such file or directory: /data/objects/...". Retrieval kept working only because
-- chunks live in Postgres.
--
-- S3 fixes it properly and needs a bucket and credentials. This needs neither: the
-- database we already depend on is durable, shared by both services, backed up with
-- everything else, and transactional with the rows that reference it.
--
-- Suitable because KB documents are small (ours is 4 MB). Postgres stores values over
-- ~2 kB out-of-line via TOAST, so a bytea column handles this size range comfortably.
-- It is NOT the right home for multi-gigabyte media; quarry.objects.MAX_OBJECT_BYTES
-- enforces that boundary rather than leaving it to discover itself.
CREATE TABLE IF NOT EXISTS objects (
    key         text PRIMARY KEY,
    data        bytea NOT NULL,
    size_bytes  bigint NOT NULL,
    created_at  timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS ix_objects_created ON objects (created_at);
