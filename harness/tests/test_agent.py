"""Native tool loop: structured calls, round caps, no reasoning replay."""

from __future__ import annotations

import json

from harness.agent import FINAL_NUDGE, run_agent
from harness.model import Reply, ScriptedModel, ToolCall
from harness.tools import ToolRegistry, calculator_tool


def reg():
    r = ToolRegistry()
    r.register(calculator_tool({"g": 9.81}))
    return r


def calls(*exprs, thinking=""):
    return Reply(content="", thinking=thinking,
                 tool_calls=[ToolCall("calc", {"expr": e}) for e in exprs])


def test_tool_round_then_answer():
    model = ScriptedModel([calls("2 * g", "1/0", thinking="PRIVATE"), "19.62 m/s^2"])
    res = run_agent(model, reg(), [{"role": "user", "content": "double g"}])
    assert res.stopped_reason == "answered" and res.content == "19.62 m/s^2"
    assert [r.ok for r in res.tool_results] == [True, False]
    second = model.calls[1]
    tool_msgs = [m for m in second["messages"] if m["role"] == "tool"]
    assert [m["content"] for m in tool_msgs] == ["19.62", "ERROR: division by zero"]
    assert "PRIVATE" not in json.dumps(second["messages"])
    assert second["tools"][0]["function"]["name"] == "calc"


def test_round_cap_counts_round_trips_and_forces_an_answer():
    model = ScriptedModel([calls("1", "2", "3"), calls("4"), "done"])
    res = run_agent(model, reg(), [{"role": "user", "content": "q"}], max_rounds=2)
    assert res.stopped_reason == "round_cap" and res.content == "done"
    assert len(res.tool_results) == 4                    # the capping round's calls all ran
    last = model.calls[-1]
    assert last["messages"][-1]["content"] == FINAL_NUDGE and "tools" not in last
    assert res.n_rounds == 2


def test_model_error_is_a_result():
    def boom(msgs, kw):
        raise TimeoutError("slow")
    res = run_agent(ScriptedModel([boom]), reg(), [])
    assert res.stopped_reason == "model_error" and "slow" in res.error
