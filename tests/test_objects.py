"""Postgres object store round-trip with a fake DB cursor (no live Postgres)."""
from __future__ import annotations

from unittest.mock import MagicMock, patch

from quarry.storage.objects import PostgresStore


def test_postgres_object_round_trip():
    store = PostgresStore()
    stored = {}

    def execute(sql, params=None):
        sql_l = " ".join(sql.split()).lower()
        if sql_l.startswith("insert into objects"):
            key, data, size = params
            stored[key] = data
            return
        if "select data from objects" in sql_l:
            key = params[0]
            row = {"data": stored[key]} if key in stored else None
            execute._row = row
            return
        if "select 1 from objects" in sql_l:
            key = params[0]
            execute._row = {"x": 1} if key in stored else None
            return
        if sql_l.startswith("delete from objects"):
            stored.pop(params[0], None)
            execute._row = None
            return
        execute._row = None

    cur = MagicMock()
    cur.execute.side_effect = execute
    cur.fetchone.side_effect = lambda: getattr(execute, "_row", None)

    with patch("quarry.db.conn") as conn_ctx:
        conn_ctx.return_value.__enter__.return_value.cursor.return_value.__enter__.return_value = cur
        uri = store.put("collections/c/documents/d/original.pdf", b"%PDF-fake")
        assert uri.startswith("pg://objects/")
        assert store.exists("collections/c/documents/d/original.pdf")
        assert store.get("collections/c/documents/d/original.pdf") == b"%PDF-fake"
        store.delete("collections/c/documents/d/original.pdf")
        assert not store.exists("collections/c/documents/d/original.pdf")
