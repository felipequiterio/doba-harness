"""plan → validate → execute → repair, against the failure modes the evals found."""

from __future__ import annotations

import json
import math

import pytest

from harness.model import Reply, ScriptedModel
from harness.program import (Program, ProgramConfig, Step, execute, needed_steps, parse_program,
                             program_schema, solve_program, validate)

MU = 3.986004418e14
CONSTANTS = {"mu_earth": MU, "R_earth": 6378137.0}
INPUTS = {"alt1_m": 300000.0, "alt2_m": 35786000.0}


def prog(*steps, answer=None):
    st = [{"name": n, "expr": e} for n, e in steps]
    return json.dumps({"steps": st, "answer": answer or st[-1]["name"]})


GOOD = prog(("r1", "R_earth + alt1_m"), ("r2", "R_earth + alt2_m"),
            ("v_c1", "sqrt(mu_earth / r1)"), ("a_t", "(r1 + r2) / 2"),
            ("v_p", "sqrt(mu_earth * (2/r1 - 1/a_t))"), ("dv1", "v_p - v_c1"))


def expected_dv1():
    r1, r2 = 6378137.0 + 3e5, 6378137.0 + 35786000.0
    return math.sqrt(MU * (2 / r1 - 2 / (r1 + r2))) - math.sqrt(MU / r1)


def run(script, **cfg):
    model = ScriptedModel(script)
    res = solve_program(model, "Hohmann first burn from 300 km to GEO.", inputs=INPUTS,
                        constants=CONSTANTS, config=ProgramConfig(**cfg))
    return res, model


# --- parse -----------------------------------------------------------------
def test_parse_structured_reply():
    p, issues = parse_program(GOOD)
    assert issues == [] and p.answer == "dv1" and len(p.steps) == 6 and not p.answer_implicit


def test_parse_lenient_fallbacks_for_unconstrained_models():
    text = '<think>[{"name":"x","expr":"1"}]</think>Here:\n```json\n[{"name": "y", "expr": "2"}]\n```'
    p, issues = parse_program(text)
    assert issues == [] and [s.name for s in p.steps] == ["y"] and p.answer_implicit


@pytest.mark.parametrize("text, truncated, msg", [
    ("", False, "empty"),
    ("not json", False, "not valid JSON"),
    ('{"steps": [{"name": "x"}], "answer": "x"}', False, "must be an object with"),
    ('{"steps": [{"name": "x", "expr": "1"}', True, "cut off at the token limit"),
])
def test_parse_failures_are_issues_not_silence(text, truncated, msg):
    p, issues = parse_program(text, truncated=truncated)
    assert p is None and msg in issues[0].message


def test_steps_missing_fields_are_not_silently_dropped():
    # The eval-era parser dropped such steps and executed the rest.
    p, issues = parse_program('{"steps": [{"name": "a", "expr": "1"}, {"expr": "2"}], "answer": "a"}')
    assert p is None and issues[0].kind == "step"


# --- validate ----------------------------------------------------------------
def v(*steps, answer=None, max_steps=32):
    p, _ = parse_program(prog(*steps, answer=answer))
    return validate(p, {**CONSTANTS, **INPUTS}, max_steps=max_steps)


def test_valid_program_has_no_issues():
    p, _ = parse_program(GOOD)
    assert validate(p, {**CONSTANTS, **INPUTS}, max_steps=32) == []


def test_undefined_step_name_gets_a_did_you_mean():          # 009's `v_t1`
    (i,) = v(("v_trans1", "1"), ("dv", "v_t1 - 1"))
    assert i.kind == "name" and i.step == 2 and "unknown name `v_t1`" in i.message
    assert "`v_trans1`" in i.message


def test_invented_constant_is_caught_before_running():        # 009's `mu_eff`
    (i,) = v(("v", "sqrt(mu_eff / 7000000)"))
    assert "unknown name `mu_eff`" in i.message and "numeric value" in i.message


def test_forward_reference_says_defined_later():
    (i,) = v(("a", "b + 1"), ("b", "2"), answer="a")
    assert "only defined later (step 2)" in i.message


def test_unknown_function_and_syntax_errors():
    issues = v(("a", "cbrt(8)"), ("b", "2 +"), answer="a")
    assert {i.kind for i in issues} == {"function", "syntax"}


@pytest.mark.parametrize("name, msg", [
    ("mu_earth", "already an input or constant"), ("sqrt", "function name"),
    ("2x", "not a valid name"), ("lambda", "not a valid name"),
])
def test_bad_step_names(name, msg):
    assert any(msg in i.message for i in v((name, "1")))


def test_duplicate_step_name():
    assert any("already defined by an earlier step" in i.message for i in v(("a", "1"), ("a", "2")))


def test_answer_must_name_a_step():
    (i,) = v(("dv_total", "1"), answer="dv_totl")
    assert i.kind == "answer" and "`dv_total`" in i.message


def test_long_plan_is_rejected_not_truncated():
    issues = v(*[(f"s{i}", "1") for i in range(5)], max_steps=4)
    assert issues[0].kind == "budget" and "5 steps; the limit is 4" in issues[0].message


# --- execute -----------------------------------------------------------------
def test_execute_runs_only_what_the_answer_needs():
    p = Program([Step("a", "2"), Step("dead", "1/0"), Step("b", "a * 3")], "b")
    assert needed_steps(p) == [0, 2]
    values, issue = execute(p, {})
    assert issue is None and values == {"a": 2.0, "b": 6.0}


def test_execute_error_names_the_step_and_its_inputs():
    p = Program([Step("x", "-4"), Step("y", "sqrt(x)")], "y")
    values, issue = execute(p, {})
    assert values == {"x": -4.0} and issue.step == 2 and "math domain" in issue.message
    assert "x = -4" in issue.message


# --- the loop ----------------------------------------------------------------
def test_solves_in_one_call_with_the_schema_as_format():
    res, model = run([GOOD])
    assert res.ok and res.value == pytest.approx(expected_dv1()) and res.n_repairs == 0
    (call,) = model.calls
    assert call["format"] == program_schema() and call["think"] is False


def test_repairs_an_undefined_name_then_solves():
    bad = prog(("r1", "R_earth + alt1_m"), ("v_c1", "sqrt(mu_earth / r1)"), ("dv1", "v_t1 - v_c1"))
    res, model = run([Reply(content=bad, thinking="SECRET REASONING"), GOOD])
    assert res.ok and res.n_repairs == 1 and res.value == pytest.approx(expected_dv1())
    repair_msgs = model.calls[1]["messages"]
    # Compact state: task, the program echoed as JSON, the problems. No reasoning.
    assert [m["role"] for m in repair_msgs] == ["system", "user", "assistant", "user"]
    assert "SECRET" not in json.dumps(repair_msgs)
    assert "unknown name `v_t1`" in repair_msgs[-1]["content"]
    assert model.calls[1]["max_tokens"] == ProgramConfig().repair_max_tokens


def test_exec_error_repair_includes_values_so_far():
    bad = prog(("x", "alt1_m - alt2_m"), ("y", "sqrt(x)"))
    res, model = run([bad, prog(("x", "alt2_m - alt1_m"), ("y", "sqrt(x)"))])
    assert res.ok and res.value == pytest.approx(math.sqrt(35486000.0))
    assert "Values computed so far: x = -3.5486e+07" in model.calls[1]["messages"][-1]["content"]


def test_truncated_plan_is_repaired_with_think_off():
    cut = Reply(content='{"steps": [{"name": "r1"', done_reason="length", thinking="...")
    res, model = run([cut, GOOD], plan_think=True)
    assert res.ok and res.n_repairs == 1
    assert [c["think"] for c in model.calls] == [True, False]
    assert "cut off" in model.calls[1]["messages"][-1]["content"]


def test_gives_up_after_max_repairs_with_the_reason():
    bad = prog(("dv", "mu_eff * 2"))
    res, model = run([bad], max_repairs=2)
    assert not res.ok and res.status == "invalid" and res.value is None
    assert len(model.calls) == 3 and res.n_repairs == 2
    assert "mu_eff" in res.error


def test_status_reflects_the_last_failure_kind():
    res, _ = run(["garbage"], max_repairs=0)
    assert res.status == "output_error"
    res, _ = run([prog(("y", "1/0"))], max_repairs=0)
    assert res.status == "exec_error"


def test_model_error_is_reported_not_raised():
    def boom(msgs, kw):
        raise ConnectionError("ollama down")
    res, _ = run([boom])
    assert res.status == "model_error" and "ollama down" in res.error


def test_unstructured_mode_sends_no_format():
    res, model = run(["```json\n" + GOOD + "\n```"], structured=False)
    assert res.ok and model.calls[0]["format"] is None


def test_no_inputs_prompt_tells_the_model_to_write_numbers():
    model = ScriptedModel([prog(("a", "2 * 3"))])
    res = solve_program(model, "What is 2 times 3?")
    assert res.ok and res.value == 6.0
    assert "write the numbers from the problem" in model.calls[0]["messages"][1]["content"]


def test_trace_records_tokens_and_context_limit():
    big = Reply(content=GOOD, prompt_tokens=7900, completion_tokens=200)
    model = ScriptedModel([big], num_ctx=8192)
    res = solve_program(model, "t", inputs=INPUTS, constants=CONSTANTS)
    d = res.trace.to_dict()
    assert d["peak_context_tokens"] == 8100 and d["calls"][0]["near_ctx_limit"]
    assert any(e["kind"] == "ctx_limit" for e in d["events"])


def test_render_shows_attempts_values_and_issues():
    bad = prog(("dv1", "v_t1"))
    res, _ = run([bad, GOOD])
    text = res.render()
    assert "attempt 1 (plan)" in text and "unknown name `v_t1`" in text
    assert "dv1 = v_p - v_c1  =>" in text and "== ok" in text
