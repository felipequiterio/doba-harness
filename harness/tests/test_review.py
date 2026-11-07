"""Answer review (harness.review) and tool guidance (Tool.hint / Tool.recover)."""

from __future__ import annotations

from harness import Reply, ScriptedModel, Tool, ToolCall, ToolRegistry, did_what_it_said, looked_up, run_agent
from harness.review import LOOK_NUDGE, ReviewState
from harness.tools import ToolResult


def reg():
    r = ToolRegistry()
    r.register(Tool("list_events", "Events on a date.", {"type": "object", "properties": {"date": {"type": "string"}},
                                                          "required": ["date"]},
                    lambda date: [{"title": "Dentista", "end": "15:00"}]))
    r.register(Tool("send_email", "Send.", {"type": "object", "properties": {"to": {"type": "string"}},
                                             "required": ["to"]}, lambda to: {"status": "sent"}))
    return r


CHECKS = [looked_up(["list_events"]), did_what_it_said(["send_email"])]


def test_answer_without_a_lookup_is_sent_back_once():
    m = ScriptedModel(["Você chega às 09:50.",
                       Reply(content="", tool_calls=[ToolCall("list_events", {"date": "2026-11-10"})]),
                       "O dentista acaba 15:00; você chega 15:50."])
    res = run_agent(m, reg(), [{"role": "user", "content": "Chego que horas?"}], review=CHECKS)
    assert res.content.endswith("15:50.") and len(m.calls) == 3
    assert m.calls[1]["messages"][-1] == {"role": "user", "content": LOOK_NUDGE}
    assert [e["check"] for e in res.trace.events if e["kind"] == "review_nudge"] == ["looked_up"]


def test_a_check_fires_at_most_once():
    m = ScriptedModel(["72 °F são 22,2 °C.", "72 °F são 22,2 °C."])
    res = run_agent(m, reg(), [{"role": "user", "content": "72 F em C?"}], review=CHECKS)
    assert res.content == "72 °F são 22,2 °C." and len(m.calls) == 2


def test_no_review_by_default():
    m = ScriptedModel(["Você chega às 09:50."])
    run_agent(m, reg(), [{"role": "user", "content": "x"}])
    assert len(m.calls) == 1


def test_promised_action_without_a_write():
    c = did_what_it_said(["send_email"])
    looked = [ToolResult("list_events", True, [])]
    nudge = c(ReviewState("O telefone é de SP. Vou enviar um email perguntando se ela vem.", looked))
    assert nudge and "Vou enviar" in nudge
    assert c(ReviewState("Vou enviar.", looked + [ToolResult("send_email", True, {})])) is None
    assert c(ReviewState("Posso enviar o email?", looked)) is None          # a question is not a promise
    assert c(ReviewState("Enviei o email.", looked)) is None
    assert c(ReviewState("I'll send it now.", looked))


def test_hint_and_recover_reach_the_model_but_not_the_value():
    r = ToolRegistry()
    r.register(Tool("find", "Find.", {"type": "object", "properties": {"q": {"type": "string"}}, "required": ["q"]},
                    lambda q: [1, 2] if q == "two" else (_ for _ in ()).throw(ValueError("nothing")),
                    hint=lambda v: "two matches" if len(v) > 1 else None,
                    recover=lambda e: "try again" if "nothing" in e else None))
    ok = r.call("find", {"q": "two"})
    assert ok.value == [1, 2] and ok.to_message()["content"] == "[1, 2]\nNOTE: two matches"
    bad = r.call("find", {"q": "x"})
    assert bad.to_message()["content"] == "ERROR: ValueError: nothing\nNOTE: try again"
