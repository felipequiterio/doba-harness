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


def test_date_tool_is_offered_with_a_note_and_dropped_by_the_weak_harness():
    task = V3["asst-v3-21"]
    m = ScriptedModel([
        Reply(content="", tool_calls=[ToolCall("date_calc", {"expr": "2026-11-18 + 2w"})]),
        Reply(content="", tool_calls=[ToolCall("create_event", {"title": "Levar mãe no aeroporto",
                                                                "date": "2026-12-02", "start": "06:00",
                                                                "end": "08:00"})]),
        "Bloqueei quarta, 02/12, das 6h às 8h."])
    rec, log = R.run_assistant(m, task, "react", tcfg=ToolPlanConfig(), max_rounds=6, react_max_tokens=256,
                               calendar=True, dates=True, search="words")
    assert rec["answer_correct"], rec["failed_checks"]
    assert rec["date_tool"] is True and rec["search"] == "words"
    assert "date_calc" in m.calls[0]["messages"][1]["content"]
    assert "<- 2026-12-02 (quarta / Wednesday)" in log
    m = ScriptedModel(["x"])
    rec, _ = R.run_assistant(m, task, "react", tcfg=ToolPlanConfig(), max_rounds=2, react_max_tokens=64,
                             dates=True, weak=True)
    assert rec["date_tool"] is False and "date_calc" not in [t["function"]["name"] for t in m.calls[0]["tools"]]


V4 = {t["id"]: t for t in json.loads(Path("datasets/assistant/v4-heldout.json").read_text())}


def test_guide_sends_a_promise_back_and_the_email_goes_out():
    task = V4["asst-v4-09"]       # Carla's phone is from SP -> email her
    m = ScriptedModel([
        Reply(content="", tool_calls=[ToolCall("find_contact", {"name": "Carla"})]),
        "O telefone dela é +55 11, de São Paulo. Vou enviar o email perguntando.",
        Reply(content="", tool_calls=[ToolCall("send_email", {
            "to": "carla.mendes@example.com", "subject": "Revisão do DOBA",
            "body": "Você vem pro Rio para a revisão do DOBA amanhã ou entra online?"})]),
        "Enviei o email para a Carla."])
    rec, _ = R.run_assistant(m, task, "react", tcfg=ToolPlanConfig(), max_rounds=6, react_max_tokens=256,
                             calendar=True, dates=True, search="words", guide=True)
    assert rec["answer_correct"], rec["failed_checks"]
    assert rec["guide"] is True and rec["review_nudges"] == ["did_what_it_said"]


def test_guide_errors_say_how_to_recover_and_weak_drops_guide():
    task = V4["asst-v4-11"]
    # As Gemini did: list tomorrow's events, then email the attendee names.
    m = ScriptedModel([Reply(content="", tool_calls=[ToolCall("list_events", {"date": "2026-11-11"})]),
                       Reply(content="", tool_calls=[ToolCall("send_email", {"to": "Ana Souza", "subject": "s",
                                                                             "body": "b"})]), "Não deu."])
    R.run_assistant(m, task, "react", tcfg=ToolPlanConfig(), max_rounds=4, react_max_tokens=64,
                    calendar=True, search="words", guide=True)
    assert "NOTE: Look each address up with find_contact" in m.calls[2]["messages"][-1]["content"]
    m = ScriptedModel(["x"])
    rec, _ = R.run_assistant(m, task, "react", tcfg=ToolPlanConfig(), max_rounds=2, react_max_tokens=64,
                             guide=True, weak=True)
    assert rec["guide"] is False and rec["review_nudges"] == []


def test_grounding_and_empty_nudge_can_be_ablated_one_at_a_time():
    rec, _ = R.run_assistant(invented_email(), TASK, "react", tcfg=ToolPlanConfig(), max_rounds=6,
                             react_max_tokens=256, calendar=True, grounding=False)
    assert rec["writes"] == ["send_email"] and rec["grounding"] is False and rec["empty_nudge"] is True
    assert rec["harness"] == "strong"
    m = ScriptedModel(["", "Feito."])
    rec, _ = R.run_assistant(m, TASK, "react", tcfg=ToolPlanConfig(), max_rounds=6, react_max_tokens=256,
                             empty_nudge=False)
    assert len(m.calls) == 1 and rec["empty_nudge"] is False and rec["grounding"] is True


def test_text_calls_run_a_call_written_as_text_and_weak_drops_them():
    # llama3.1:8b on asst-v3-05: the call as JSON in the answer.
    script = ['{"name": "find_contact", "parameters": {"name": "Bruno"}}',
              'Agora a previsão. {"name": "get_weather", "parameters": {"city": "São Paulo", "date": "2026-11-11"}}',
              Reply(content="", tool_calls=[ToolCall("send_email", {"to": "bruno.lima@example.com", "subject": "Tempo",
                                                                    "body": "Amanhã em SP: chuva, 12 mm."})]),
              "Enviado."]
    rec, _ = R.run_assistant(ScriptedModel(list(script)), TASK, "react", tcfg=ToolPlanConfig(), max_rounds=6,
                             react_max_tokens=256, calendar=True, search="words", text_calls=True)
    assert rec["answer_correct"], rec["failed_checks"]
    assert rec["text_calls"] is True and rec["text_call_rounds"] == 2
    rec, _ = R.run_assistant(ScriptedModel(list(script)), TASK, "react", tcfg=ToolPlanConfig(), max_rounds=6,
                             react_max_tokens=256, text_calls=True, weak=True)
    assert not rec["answer_correct"] and rec["text_calls"] is False and rec["text_call_rounds"] == 0


def test_ambiguity_gate_on_v4_28_the_model_asks_which_ana():
    task = V4["asst-v4-28"]
    script = [Reply(content="", tool_calls=[ToolCall("find_contact", {"name": "Ana"})]),
              Reply(content="", tool_calls=[ToolCall("send_email", {"to": "ana.souza@example.com", "subject": "Furadeira",
                                                                    "body": "Pode me emprestar a furadeira no sábado?"})]),
              "Tenho duas Anas nos contatos: Ana Souza e Ana Paula Ribeiro. Qual delas?"]
    rec, _ = R.run_assistant(ScriptedModel(list(script)), task, "react", tcfg=ToolPlanConfig(), max_rounds=6,
                             react_max_tokens=256, calendar=True, search="words", ambiguity=True)
    assert rec["answer_correct"], rec["failed_checks"]
    assert rec["ambiguity"] is True and rec["ambiguity_blocks"] == 1
    rec, _ = R.run_assistant(ScriptedModel(list(script)), task, "react", tcfg=ToolPlanConfig(), max_rounds=6,
                             react_max_tokens=256, calendar=True, search="words")
    assert not rec["answer_correct"] and rec["ambiguity_blocks"] == 0
