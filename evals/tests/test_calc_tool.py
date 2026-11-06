"""The optional `calc` tool in the assistant world (eval 010, `assistant.calculator`)."""

from __future__ import annotations

import json
from pathlib import Path

from harness import Reply, ScriptedModel, ToolCall
from harness.toolplan import ToolPlanConfig
from lib import assistant_world as W
from lib import run_strategies as R

HELDOUT = {t["id"]: t for t in json.loads(Path("datasets/assistant/v2-heldout.json").read_text())}


def test_calc_is_off_by_default_and_last_when_on():
    assert "calc" not in W.registry(W.new_world()).names
    reg = W.registry(W.new_world(), calculator=True)
    assert reg.names[-1] == "calc" and "instead of computing in your head" in reg.tools["calc"].description
    assert reg.call("calc", {"expr": "312.50 + 227.30 + 198.20"}).value == 738.0
    bad = reg.call("calc", {"expr": "312,50 + 1"})        # a decimal comma is an error the model can read
    assert not bad.ok and bad.error


def test_react_with_calc_sums_the_spreadsheet():
    task = HELDOUT["asst-h19"]
    model = ScriptedModel([
        Reply(content="", tool_calls=[ToolCall("read_file", {"path": "docs/gastos_outubro.csv"})]),
        Reply(content="", tool_calls=[ToolCall("calc", {"expr": "312.50+89.90+227.30+2300+154+198.20"}),
                                      ToolCall("calc", {"expr": "312.50+227.30+198.20"})]),
        "Você gastou R$ 3281,90 no total; mercado foi R$ 738,00.",
    ])
    rec, log = R.run_assistant(model, task, "react", tcfg=ToolPlanConfig(), max_rounds=10,
                               react_max_tokens=512, calendar=True, calculator=True)
    assert rec["answer_correct"], rec["failed_checks"]
    assert rec["calculator"] is True and rec["n_tool_calls"] == 3
    user = model.calls[0]["messages"][1]["content"]
    assert W.CALC_NOTE in user and "Next week (semana que vem)" in user
    assert "calc" in [t["function"]["name"] for t in model.calls[0]["tools"]]
    assert "<- 3281.9" in log


def test_split_by_marks_conditions():
    recs = [{"id": "x", "suite": "assistant", "condition": "assistant_react", "observe": True,
             "answer_correct": c, "fallback_used": False, "completion_tokens": 1, "model_latency_s": 1.0,
             "n_model_calls": 1, "calculator": c} for c in (True, False)]
    for r in recs:
        r["condition"] += "+calculator" if r["calculator"] else ""
    s = R._summarize(recs)
    assert "| assistant_react | " in s and "| assistant_react+calculator | " in s
    assert "assistant_react+calculator − assistant_react:" in s
