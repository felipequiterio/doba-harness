"""Numeric ReAct, the stop tool, and the plan / react / fallback strategies."""

from __future__ import annotations

import json

import pytest

from harness import Reply, ScriptedModel, ToolCall, ToolRegistry, Tool, run_agent
from harness.react import solve_react
from harness.strategies import solve_numeric

BAD_PLAN = json.dumps({"steps": [{"name": "x", "expr": "nope * 2"}], "answer": "x"})
GOOD_PLAN = json.dumps({"steps": [{"name": "x", "expr": "r * 2"}], "answer": "x"})


def calls(*cs):
    return Reply(content="", tool_calls=[ToolCall(n, a) for n, a in cs])


def test_run_agent_stops_on_a_stop_tool():
    reg = ToolRegistry()
    reg.register(Tool("answer", "", {"type": "object", "properties": {"value": {"type": "number"}},
                                     "required": ["value"]}, lambda value: value))
    m = ScriptedModel([calls(("answer", {"value": 3}))])
    res = run_agent(m, reg, [{"role": "user", "content": "go"}], stop_tools=["answer"])
    assert res.stopped_reason == "answered" and res.final.value == 3 and len(m.calls) == 1


def test_a_failed_stop_tool_call_does_not_stop():
    reg = ToolRegistry()
    reg.register(Tool("answer", "", {"type": "object", "properties": {"value": {"type": "number"}},
                                     "required": ["value"]}, lambda value: value))
    m = ScriptedModel([calls(("answer", {"value": "x"})), "done"])
    res = run_agent(m, reg, [{"role": "user", "content": "go"}], stop_tools=["answer"])
    assert res.final is None and res.stopped_reason == "answered" and res.content == "done"


def test_react_names_values_and_answers_with_the_tool():
    m = ScriptedModel([calls(("calc", {"expr": "r * 2", "name": "d"})),
                       calls(("calc", {"expr": "d + 1"})),
                       calls(("answer", {"value": 7}))])
    res = solve_react(m, "double r plus one", inputs={"r": 3.0})
    assert res.ok and res.value == 7 and res.answered_by == "answer_tool"
    assert res.values == {"d": 6.0} and res.n_tool_calls == 3
    assert m.calls[0]["tools"][0]["function"]["name"] == "calc"


def test_react_rejects_a_name_that_shadows_an_input():
    m = ScriptedModel([calls(("calc", {"expr": "1", "name": "r"})), calls(("answer", {"value": 1}))])
    res = solve_react(m, "t", inputs={"r": 3.0})
    tool_msgs = [x for x in m.calls[1]["messages"] if x["role"] == "tool"]
    assert "already an input" in tool_msgs[0]["content"] and res.values == {}


def test_react_falls_back_to_the_last_number_in_text():
    res = solve_react(ScriptedModel(["The answer is 4,200.5 m/s"]), "t")
    assert res.ok and res.value == 4200.5 and res.answered_by == "text"
    res = solve_react(ScriptedModel(["I cannot"]), "t")
    assert res.status == "no_answer" and res.value is None


def test_plan_strategy_does_not_fall_back():
    res = solve_numeric(ScriptedModel([BAD_PLAN]), "t", "plan", inputs={"r": 2.0})
    assert res.status == "invalid" and res.stages == ["plan"] and not res.fallback_used


def test_plan_react_falls_back_with_the_failed_plan_as_context():
    def react(messages, kw):
        if not kw.get("tools"):
            return BAD_PLAN
        return calls(("answer", {"value": 4}))
    m = ScriptedModel([react])
    res = solve_numeric(m, "t", "plan_react", inputs={"r": 2.0})
    assert res.ok and res.value == 4 and res.stages == ["plan", "react"]
    react_prompt = [c for c in m.calls if c.get("tools")][0]["messages"][1]["content"]
    assert "An earlier attempt" in react_prompt and "nope" in react_prompt


def test_plan_think_replans_with_thinking_on():
    def reply(messages, kw):
        return GOOD_PLAN if kw.get("think") else BAD_PLAN
    m = ScriptedModel([reply])
    res = solve_numeric(m, "t", "plan_think", inputs={"r": 2.0})
    assert res.ok and res.value == 4 and res.stages == ["plan", "plan_think"]
    assert [c["think"] for c in m.calls] == [False, False, False, True]


def test_no_fallback_when_the_plan_works():
    for s in ("plan_react", "plan_think"):
        res = solve_numeric(ScriptedModel([GOOD_PLAN]), "t", s, inputs={"r": 2.0})
        assert res.ok and res.stages == ["plan"]


def test_inputs_are_extracted_once_for_both_stages():
    extraction = json.dumps({"inputs": [{"name": "radius", "value": 2, "unit": "km"}]})

    def reply(messages, kw):
        props = (kw.get("format") or {}).get("properties") or {}
        if "inputs" in props:
            return extraction
        if kw.get("tools"):
            return calls(("answer", {"value": 1}))
        return BAD_PLAN
    m = ScriptedModel([reply])
    res = solve_numeric(m, "A radius of 2 km.", "plan_react", extract=True)
    assert res.extraction.inputs == {"radius_m": 2000.0}
    n_extract = sum(1 for c in m.calls if "inputs" in ((c.get("format") or {}).get("properties") or {}))
    assert n_extract == 1
    react_prompt = [c for c in m.calls if c.get("tools")][0]["messages"][1]["content"]
    assert "radius_m = 2000" in react_prompt and "(2 km)" in react_prompt


def test_unknown_strategy():
    with pytest.raises(ValueError):
        solve_numeric(ScriptedModel(["x"]), "t", "vote")


def test_an_empty_reply_is_nudged_once():
    reg = ToolRegistry()
    m = ScriptedModel(["", "Done."])
    res = run_agent(m, reg, [{"role": "user", "content": "go"}])
    assert res.content == "Done." and res.stopped_reason == "answered" and len(m.calls) == 2
    assert "was empty" in m.calls[1]["messages"][-1]["content"]
    m = ScriptedModel(["", ""])
    res = run_agent(m, reg, [{"role": "user", "content": "go"}])
    assert res.content == "" and len(m.calls) == 2
    res = run_agent(ScriptedModel([""]), reg, [{"role": "user", "content": "go"}], empty_nudges=0)
    assert res.stopped_reason == "answered"
