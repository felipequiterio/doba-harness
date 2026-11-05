"""Evals → harness core: config mapping, the stub, and record fields."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from harness import ScriptedModel
from lib import harness_bridge as hb
from lib import run_knowledge
from lib.run import _load_config

PROBLEM = {
    "id": "t-h", "statement": "Circular speed at 7000 km radius, in m/s.",
    "given": {"radius_m": 7000000.0, "label": "LEO", "flag": True},
    "expected": {"value": 7546.05, "unit": "m/s"},
}
CONSTANTS = {"mu_earth": 3.986004418e14, "name": "earth"}


def test_model_and_program_config_from_the_009_config():
    cfg = _load_config(Path("009-decomposition-vs-knowledge/config.yaml"))
    m = hb.model_from_cfg(cfg["local_model"])
    assert m.name == "qwen3.5:4b" and m.num_ctx == 24576 and m.base_url == "http://localhost:11434"
    pc = hb.program_config(cfg["harness"], temperature=0.0)
    assert pc.plan_think is False and pc.max_repairs == 2 and pc.temperature == 0.0
    assert hb.program_config(cfg["harness"], think=True).plan_think is True


def test_program_config_rejects_unknown_keys():
    with pytest.raises(ValueError, match="plan_thinking"):
        hb.program_config({"plan_thinking": True})


def test_solve_passes_only_numeric_given_and_constants():
    model = ScriptedModel([json.dumps({"steps": [{"name": "v", "expr": "sqrt(mu_earth / radius_m)"}],
                                       "answer": "v"})])
    res = hb.solve(model, PROBLEM, reference="", constants=CONSTANTS, use_given=True,
                   config=hb.program_config({}))
    assert res.ok and res.value == pytest.approx(7546.05, rel=1e-4)
    prompt = model.calls[0]["messages"][1]["content"]
    assert "radius_m = 7000000" in prompt and "label" not in prompt and "flag" not in prompt


def test_nogiven_withholds_inputs():
    model = ScriptedModel([json.dumps({"steps": [{"name": "v", "expr": "1"}], "answer": "v"})])
    hb.solve(model, PROBLEM, reference="", constants=CONSTANTS, use_given=False,
             config=hb.program_config({}))
    assert "radius_m" not in model.calls[0]["messages"][1]["content"]


def test_record_fields_after_a_repair():
    bad = json.dumps({"steps": [{"name": "v", "expr": "sqrt(mu_eff / radius_m)"}], "answer": "v"})
    good = bad.replace("mu_eff", "mu_earth")
    res = hb.solve(ScriptedModel([bad, good]), PROBLEM, reference="", constants=CONSTANTS,
                   use_given=True, config=hb.program_config({}))
    text, f = hb.record_fields(res, "m/s")
    assert text.startswith("FINAL_ANSWER: 7546.") and text.endswith(" m/s")
    assert f["stopped_reason"] == "ok" and f["n_repairs"] == 1 and f["n_model_calls"] == 2
    assert "mu_eff" in f["repair_issues"][0][0]
    assert f["plan"] == [{"name": "v", "expr": "sqrt(mu_earth / radius_m)"}]


def test_failed_solve_has_no_final_answer():
    res = hb.solve(ScriptedModel(["nope"]), PROBLEM, reference="", constants=CONSTANTS,
                   use_given=True, config=hb.program_config({"max_repairs": 0}))
    text, f = hb.record_fields(res, "m/s")
    assert "FINAL_ANSWER" not in text and f["final_value"] is None and not f["plan_ok"]


def test_stub_writes_the_expected_value():
    res = hb.solve(hb.stub_model(PROBLEM), PROBLEM, reference="", constants={}, use_given=True,
                   config=hb.program_config({}))
    assert res.value == pytest.approx(7546.05)


def test_harness_conditions_are_opt_in():
    assert set(run_knowledge.HARNESS_CONDS).isdisjoint(run_knowledge.DEFAULT_CONDS)
    assert all(c in run_knowledge.CONDITIONS for c in run_knowledge.HARNESS_CONDS)


def test_extract_conditions_withhold_given_and_extract():
    assert run_knowledge.CONDITIONS["harness_oracle_extract"] == ("harness_extract", "oracle", False)
    assert hb.program_config({}, extract=True).extract_inputs is True
    assert hb.program_config({}).extract_inputs is False


def test_stub_handles_the_extraction_call():
    res = hb.solve(hb.stub_model(PROBLEM), PROBLEM, reference="", constants={}, use_given=False,
                   config=hb.program_config({}, extract=True))
    text, f = hb.record_fields(res, "m/s")
    assert res.ok and f["extracted"] == [] and f["n_extract_repairs"] == 0


CARD_A = {"name": "a", "equation": "v = sqrt(mu / r)", "variables": {}, "when": ""}
CARD_B = {"name": "b", "equation": "v = sqrt(mu/r)", "variables": {}, "when": ""}     # same as a
CARD_C = {"name": "c", "equation": "T = 2*pi*sqrt(a^3/mu)", "variables": {}, "when": ""}


def test_retrieval_conditions_are_harness_extract_runs():
    assert run_knowledge.CONDITIONS["harness_raghop_extract"] == ("harness_extract", "rag_hop", False)
    assert run_knowledge.CONDITIONS["harness_select_extract"] == ("harness_extract", "select", False)


def test_card_recall_counts_a_same_equation_card():
    pool = {c["name"]: c for c in (CARD_A, CARD_B, CARD_C)}
    assert hb.card_recall([CARD_A], [CARD_B, CARD_C], pool) == 0.5
    assert hb.card_recall([], [], pool) == 1.0


def test_stub_selects_the_oracle_cards_and_selection_tokens_are_in_the_trace():
    problem = {**PROBLEM, "oracle_cards": [CARD_C, CARD_B]}
    lib = hb.CardLibrary([CARD_A, CARD_B, CARD_C])
    model = hb.stub_model(problem)
    tr = hb.Trace()
    sel = hb.select(model, problem, lib, k=5, rcfg={}, temperature=0.2, trace=tr)
    assert [c["name"] for c in sel.cards] == ["c", "a"] and not sel.fallback   # b is a's alias
    res = hb.solve(model, problem, reference="", constants={}, use_given=False,
                   config=hb.program_config({}, extract=True), trace=tr)
    assert res.ok and [c.role for c in res.trace.calls] == ["select", "extract", "plan"]


def test_009_config_has_the_retrieval_keys():
    cfg = _load_config(Path("009-decomposition-vs-knowledge/config.yaml"))
    r = cfg["retrieval"]
    assert r["top_k"] == 5 and r["hop_seeds"] == 3 and r["select_think"] is False
