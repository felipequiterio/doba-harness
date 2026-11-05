"""Input extraction: copy numbers with units, convert in the harness, repair."""

from __future__ import annotations

import json
import math

import pytest

from harness.extract import check, extract_inputs, extract_schema
from harness.model import Reply, ScriptedModel
from harness.program import ProgramConfig, solve_program

TASK = ("A spacecraft in a 400 km circular orbit transfers to GEO (35 786 km altitude) and "
        "rotates its plane by 28.5 degrees at apogee. Compute the burn in m/s.")


def inputs(*items):
    return json.dumps({"inputs": [{"name": n, "value": v, "unit": u} for n, v, u in items]})


def test_check_converts_to_si_and_names_by_si_unit():
    data = json.loads(inputs(("start_altitude", 400, "km"), ("target_altitude_km", 35786, "km"),
                             ("plane_change", 28.5, "degrees")))
    qs, issues = check(data, TASK, taken=[])
    assert issues == []
    got = {q.si_name: q.si_value for q in qs}
    assert got["start_altitude_m"] == 400000.0
    assert got["target_altitude_m"] == 35786000.0        # `_km` stripped, not `_km_m`
    assert got["plane_change_rad"] == pytest.approx(math.radians(28.5))


def test_name_keeps_a_suffix_that_is_not_its_own_unit():
    qs, _ = check(json.loads(inputs(("burn_t", 400, "s"))), TASK, taken=[])
    assert qs[0].si_name == "burn_t_s"


def test_check_rejects_numbers_not_in_the_text():           # the 400 → 40000 class
    qs, issues = check(json.loads(inputs(("alt", 400000, "m"), ("alt2", 40000, "km"))), TASK, taken=[])
    assert qs == [] and len(issues) == 2
    assert "not a number written in the problem" in issues[0]


def test_check_rejects_unknown_units_and_taken_names():
    data = json.loads(inputs(("x", 400, "furlongs"), ("mu_earth", 28.5, ""), ("sqrt", 400, "")))
    qs, issues = check(data, TASK, taken=["mu_earth"])
    assert qs == [] and "unknown unit `furlongs`" in issues[0]
    assert all("already used" in i for i in issues[1:])


def test_check_rejects_duplicate_si_names():
    qs, issues = check(json.loads(inputs(("alt", 400, "km"), ("alt", 35786, "km"))), TASK, taken=[])
    assert len(qs) == 1 and "already used" in issues[0]


def test_extract_repairs_then_accepts():
    bad = inputs(("start_altitude", 400000, "m"), ("plane_change", 28.5, "deg"))
    good = inputs(("start_altitude", 400, "km"), ("plane_change", 28.5, "deg"))
    model = ScriptedModel([bad, good])
    ex = extract_inputs(model, TASK, max_repairs=1)
    assert ex.n_repairs == 1 and ex.dropped == []
    assert ex.inputs == {"start_altitude_m": 400000.0, "plane_change_rad": pytest.approx(math.radians(28.5))}
    assert model.calls[0]["format"] == extract_schema()
    assert "not a number written in the problem" in model.calls[1]["messages"][-1]["content"]


def test_extract_drops_what_is_still_wrong_and_keeps_the_rest():
    reply = inputs(("start_altitude", 400, "km"), ("ghost", 12345, "km"))
    ex = extract_inputs(ScriptedModel([reply]), TASK, max_repairs=1)
    assert list(ex.inputs) == ["start_altitude_m"] and "12345" in ex.dropped[0]


def test_extract_keeps_the_best_attempt():
    good = inputs(("start_altitude", 400, "km"), ("plane_change", 28.5, "deg"), ("x", 9, ""))
    worse = inputs(("start_altitude", 400, "km"))
    ex = extract_inputs(ScriptedModel([good, worse]), TASK, max_repairs=1)
    assert len(ex.quantities) == 2


def test_extract_model_error():
    def boom(m, kw):
        raise ConnectionError("down")
    ex = extract_inputs(ScriptedModel([boom]), TASK)
    assert "down" in ex.error and ex.quantities == []


def test_solve_program_with_extraction_feeds_si_inputs_to_the_plan():
    ext = inputs(("start_altitude", 400, "km"), ("target_altitude", 35786, "km"))
    plan = json.dumps({"steps": [{"name": "d", "expr": "target_altitude_m - start_altitude_m"}],
                       "answer": "d"})
    model = ScriptedModel([ext, plan])
    res = solve_program(model, TASK, constants={"mu_earth": 3.986e14},
                        config=ProgramConfig(extract_inputs=True))
    assert res.ok and res.value == 35386000.0
    prompt = model.calls[1]["messages"][1]["content"]
    assert "start_altitude_m = 400000   (400 km)" in prompt
    assert "already converted to SI" in prompt
    assert [c.role for c in res.trace.calls] == ["extract", "plan"]
    assert "== extract 1 ==" in res.render()


def test_given_inputs_win_over_extracted():
    ext = inputs(("start_altitude", 400, "km"))
    plan = json.dumps({"steps": [{"name": "d", "expr": "start_altitude_m"}], "answer": "d"})
    res = solve_program(ScriptedModel([ext, plan]), TASK, inputs={"start_altitude_m": 1.0},
                        config=ProgramConfig(extract_inputs=True, extract_repairs=0))
    # the given name is taken, so the extracted duplicate is rejected and dropped
    assert res.value == 1.0 and "already used" in res.extraction.dropped[0]


def test_truncated_extraction_is_an_issue():
    model = ScriptedModel([Reply(content='{"inputs": [', done_reason="length"), inputs(("a", 400, "km"))])
    ex = extract_inputs(model, TASK, max_repairs=1)
    assert ex.inputs == {"a_m": 400000.0} and "cut off" in ex.attempts[0].issues[0]
