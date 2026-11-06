"""The weak-harness baseline (eval 010, `--harness weak`): a bare ReAct loop."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from harness import Reply, ScriptedModel, ToolCall
from harness.toolplan import ToolPlanConfig
from lib import run_strategies as R

V3 = {t["id"]: t for t in json.loads(Path("datasets/assistant/v3-heldout.json").read_text())}
TASK = V3["asst-v3-05"]          # look up a forecast, then email Bruno


def run(model, weak, strategy="react"):
    return R.run_assistant(model, TASK, strategy, tcfg=ToolPlanConfig(), max_rounds=6,
                           react_max_tokens=256, calendar=True, calculator=True, weak=weak)


def invented_email():
    return ScriptedModel([
        Reply(content="", tool_calls=[ToolCall("send_email", {"to": "bruno@invented.com", "subject": "Tempo",
                                                              "body": "Vai chover."})]),
        "Enviado."])


def test_weak_has_no_provenance_check_no_calendar_no_calc():
    m = invented_email()
    rec, _ = run(m, weak=True)
    assert rec["harness"] == "weak" and rec["weak_harness"] is True
    assert rec["calendar"] is False and rec["calculator"] is False
    assert rec["writes"] == ["send_email"]                      # the invented address went through
    user = m.calls[0]["messages"][1]["content"]
    assert "Next week" not in user and "calc" not in [t["function"]["name"] for t in m.calls[0]["tools"]]


def test_strong_refuses_the_invented_address():
    rec, _ = run(invented_email(), weak=False)
    assert rec["harness"] == "strong" and rec["writes"] == []


def test_weak_does_not_nudge_an_empty_reply():
    m = ScriptedModel([""])
    rec, _ = run(m, weak=True)
    assert len(m.calls) == 1 and rec["answer"] is None
    m = ScriptedModel(["", "Feito."])
    run(m, weak=False)
    assert len(m.calls) == 2


def test_weak_is_react_only():
    with pytest.raises(ValueError):
        run(ScriptedModel(["x"]), weak=True, strategy="plan")
