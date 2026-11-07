"""search="words": search_notes / search_events match content words, best first."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from harness.grounding import Grounding
from lib import assistant_world as W

V3 = json.loads(Path("datasets/assistant/v3-heldout.json").read_text())
V4 = json.loads(Path("datasets/assistant/v4-heldout.json").read_text())
V5 = json.loads(Path("datasets/assistant/v5-heldout.json").read_text())
V6 = json.loads(Path("datasets/assistant/v6-heldout.json").read_text())
V7 = json.loads(Path("datasets/assistant/v7-heldout.json").read_text())


def test_word_score_drops_stopwords_and_matches_plurals():
    assert W.word_score("planos de internet", "Plano internet Vivo") == 2
    assert W.word_score("o da de", "anything") == 0
    assert W.word_score("CPF", "Compra geladeira") == 0
    assert not W._word_match("da", "dados")             # short words must be equal


def test_literal_is_the_default_and_words_finds_phrases():
    w = W.new_world()
    assert W.registry(w).call("search_notes", {"query": "endereço Carla"}).value == []
    hits = W.registry(w, search="words").call("search_notes", {"query": "endereço Carla"}).value
    assert hits[0]["title"] == "Endereço da Carla"
    ev = W.registry(w, search="words").call("search_events", {"query": "almoço com o Bruno"}).value
    assert ev[0]["title"] == "Almoço com Bruno" and len(ev) > 1     # best match first, others after
    with pytest.raises(ValueError):
        W.registry(w, search="fuzzy")


@pytest.mark.parametrize("task", V3 + V4 + V5 + V6 + V7, ids=[t["id"] for t in V3 + V4 + V5 + V6 + V7])
def test_v3_to_v7_golden_passes_with_word_search(task):
    w = W.new_world(task.get("world_patch"))
    reg = W.registry(w, search="words")
    g = Grounding.from_texts([task["request"]])
    for name, args in task["golden"]["calls"]:
        r = reg.call(name, args, grounding=g)
        assert r.ok, (task["id"], name, r.error)
    ok, failed = W.check(task, w, task["golden"]["answer"])
    assert ok, (task["id"], failed)
