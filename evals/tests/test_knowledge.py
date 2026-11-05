"""Eval 009 plumbing: BM25 card retrieval, the decomposer's no-given arm and
reasoning-free plan parsing, and the retrieved-cards header."""

from __future__ import annotations

import json
from pathlib import Path

from lib import run_knowledge
from lib.conditions import ORACLE_HEADER, build_messages
from lib.decompose import solve_decomposed
from lib.retrieve import BM25, card_pool, recall, tokenize
from lib.run import _load_config, _load_dataset
from tests.test_conditions import ScriptedClient, _ollama_turn

CARDS = [
    {"name": "vis-viva", "equation": "v = sqrt(mu * (2/r - 1/a))",
     "variables": {"v": "orbital speed [m/s]"}, "when": "Any point on a Keplerian orbit."},
    {"name": "simple-plane-change", "equation": "dv = 2 v sin(theta/2)",
     "variables": {"theta": "plane change angle [rad]"}, "when": "Pure inclination change."},
    {"name": "synodic-period", "equation": "1/S = |1/T1 - 1/T2|",
     "variables": {"S": "synodic period [s]"}, "when": "Launch windows between two planets."},
]

PROBLEM = {
    "id": "t-009",
    "statement": "A satellite at 7000 km radius rotates its plane by 10 degrees. Compute the burn in m/s.",
    "given": {"radius_m": 7000000.0, "plane_change_deg": 10.0},
    "expected": {"value": 1.0, "unit": "m/s"},
    "oracle_cards": [CARDS[1]],
}


def test_tokenize_splits_snake_and_kebab_case():
    assert tokenize("vis-viva v_c plane_change") == ["vis", "viva", "plane", "change"]


def test_bm25_ranks_the_lexically_matching_card_first():
    bm = BM25(CARDS)
    assert bm.top_k("rotate the orbital plane: plane change angle", 1)[0]["name"] == "simple-plane-change"
    assert bm.top_k("launch window between two planets", 1)[0]["name"] == "synodic-period"


def test_bm25_is_deterministic_on_ties():
    bm = BM25(CARDS)
    assert [c["name"] for c in bm.top_k("zzz unrelated", 3)] == sorted(c["name"] for c in CARDS)


def test_card_pool_dedupes_by_name():
    pool = card_pool([{"oracle_cards": [CARDS[0], CARDS[1]]}, {"oracle_cards": [CARDS[0]]}])
    assert [c["name"] for c in pool] == ["simple-plane-change", "vis-viva"]


def test_recall():
    assert recall([CARDS[0]], [CARDS[0], CARDS[1]]) == 0.5
    assert recall([], []) == 1.0


def test_dataset_pool_covers_every_oracle_card():
    cfg = _load_config(Path("009-decomposition-vs-knowledge/config.yaml"))
    problems = _load_dataset(cfg)
    names = {c["name"] for c in card_pool(problems)}
    assert all(c["name"] in names for p in problems for c in p.get("oracle_cards") or [])


def test_retrieved_cards_are_not_called_correct():
    msgs = build_messages({**PROBLEM, "oracle_cards": CARDS}, "C3", cards_header=run_knowledge.RAG_HEADER)
    assert run_knowledge.RAG_HEADER in msgs[1]["content"]
    assert ORACLE_HEADER not in msgs[1]["content"]
    # Default (oracle) header unchanged.
    assert ORACLE_HEADER in build_messages(PROBLEM, "C3")[1]["content"]


def _plan(*steps: tuple[str, str]) -> str:
    return json.dumps([{"name": n, "expr": e} for n, e in steps])


def test_decomp_uses_given_values_by_default():
    client = ScriptedClient([_ollama_turn(_plan(("dv", "radius_m / 7000000")))])
    dr = solve_decomposed(client=client, model_name="m", problem=PROBLEM, cards_block="",
                          expected_unit="m/s")
    assert "radius_m = 7000000.0" in client.sent[0][1]["content"]
    assert dr.final_value == 1.0 and dr.stopped_reason == "decomposed"


def test_decomp_nogiven_hides_given_values():
    client = ScriptedClient([_ollama_turn(_plan(("dv", "radius_m / 7000000")))])
    dr = solve_decomposed(client=client, model_name="m", problem=PROBLEM, cards_block="",
                          expected_unit="m/s", use_given=False)
    prompt = client.sent[0][1]["content"]
    assert "radius_m" not in prompt and "plane_change_deg" not in prompt
    # …and the namespace too: a plan that names a given variable fails.
    assert dr.final_value is None and dr.stopped_reason == "exec_error"


def test_plan_inside_reasoning_is_not_executed():
    # Thinking ran out mid-sketch: the only JSON is inside <think>, the answer
    # is empty. That must not be parsed as the plan; the no-think retry is.
    cut_off = _ollama_turn("", thinking=f"maybe {_plan(('dv', '999'))} hmm")
    retry = _ollama_turn(_plan(("dv", "2 * 0.5")))
    client = ScriptedClient([cut_off, retry])
    dr = solve_decomposed(client=client, model_name="m", problem=PROBLEM, cards_block="",
                          expected_unit="m/s")
    assert len(client.sent) == 2
    assert dr.final_value == 1.0


def test_rag_cards_get_their_own_prefix_in_the_plan_prompt():
    client = ScriptedClient([_ollama_turn(_plan(("dv", "1")))])
    solve_decomposed(client=client, model_name="m", problem=PROBLEM,
                     cards_block=run_knowledge.RAG_HEADER + "\n- vis-viva", expected_unit="m/s",
                     cards_prefix="")
    prompt = client.sent[0][1]["content"]
    assert "(use these)" not in prompt and run_knowledge.RAG_HEADER in prompt


def test_plan_longer_than_max_steps_is_not_truncated_and_scored():
    # A truncated plan's last step is an intermediate, not the answer.
    plan = _plan(*[(f"s{i}", str(i)) for i in range(5)])
    client = ScriptedClient([_ollama_turn(plan)])
    dr = solve_decomposed(client=client, model_name="m", problem=PROBLEM, cards_block="",
                          expected_unit="m/s", max_steps=4)
    assert dr.stopped_reason == "plan_too_long" and dr.final_value is None
    assert dr.n_planned == 5 and "FINAL_ANSWER" not in dr.final_text
