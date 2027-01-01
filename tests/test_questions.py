"""A message with several questions is searched for each of them (retrieval/questions.py)."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from quarry.retrieval import questions, search

MESSAGE = "How do I reset the terminal? What does error E6 mean?"
PARTS = ["How do I reset the terminal?", "What does error E6 mean?"]


@pytest.mark.parametrize("message, expected", [
    (MESSAGE, PARTS),
    ("How do I reset the terminal and where is the power button", ["How do I reset the terminal", "where is the power button"]),
    ("Hi, two questions. How do I reset the terminal? Also, what does error E6 mean?",
     ["How do I reset the terminal?", "what does error E6 mean?"]),
    ("how do I add a user\nhow do I delete a page\nwhere are my invoices",
     ["how do I add a user", "how do I delete a page", "where are my invoices"]),
])
def test_separate_questions_are_found(message, expected):
    assert questions.split(message) == expected


@pytest.mark.parametrize("message", [
    "", "reset terminal", "How do I reset the terminal?", "pros and cons of leasing and buying a car",
    "What was the revenue of Illumina, Inc. in 2006?", "When was the U.S. Tax Cuts and Jobs Act enacted?",
    "Where is the sleep timer? What is the use of it?",                                 # the second leans on the first
    "Where are the fix packs for Cast Iron? Where can I find the fix packs for Cast Iron?",              # a repeat
    "I updated the plugin last week and now the page is blank on every phone we tried, also after clearing "
    "the cache and logging in again. Is there a known bug? How do I roll back?",          # mostly a description
    "How do I add a user? What is a role? Why is billing off? Who is the owner? Where is the log?",      # a list
    "¿Cómo reinicio el terminal? ¿Qué significa el error E6?",                         # only English is recognised
])
def test_left_whole(message):
    assert questions.split(message) == []


def test_results_are_taken_in_turn_and_each_chunk_once():
    def hits(*ids):
        return [SimpleNamespace(chunk_id=i) for i in ids]
    picked = questions.in_turn([hits(1, 2, 3), hits(2, 4), hits()], k=4)
    assert [h.chunk_id for h in picked] == [1, 2, 4, 3]
    assert questions.in_turn([[]], k=4) == []


@pytest.mark.parametrize("index_setting, request_setting, expected", [
    (None, None, True), (False, None, False), (None, False, False), (False, True, True)])
def test_on_by_default_and_reported(index_setting, request_setting, expected):
    searched = []

    async def encode_one(text):
        return [0.0]

    def retrieve(**asked):
        searched.append(asked["query_text"])
        return [SimpleNamespace(chunk_id=asked["query_text"])], 1.0
    index = {"id": "i", "embedder_name": "e", "embedding_dim": 1,
             "config": {"retrieval": {} if index_setting is None else {"split_questions": index_setting}}}
    with patch.object(search.embedder_pool, "pool_for", return_value=SimpleNamespace(encode_one=encode_one)), \
         patch.object(search.query, "retrieve", side_effect=retrieve):
        found = asyncio.run(search.search(index, MESSAGE, split_questions=request_setting))
    assert sorted(searched) == sorted([MESSAGE, *PARTS] if expected else [MESSAGE])
    assert [h.chunk_id for h in found.hits] == ([MESSAGE, *PARTS] if expected else [MESSAGE])
    assert found.parts == (PARTS if expected else [])
