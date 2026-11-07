"""Tool calls written as text (harness.textcalls) and the loop running them."""

from __future__ import annotations

from harness import ScriptedModel, ToolRegistry, parse_text_calls, run_agent
from harness.tools import Tool

NAMES = ["get_weather", "create_event"]


def test_llama_shape_after_a_plan():
    text = ('To answer the question, we need to get the weather forecast.\n\n'
            '{"name": "get_weather", "parameters": {"city": "S\\u00e3o Paulo", "date": "2026-11-11"}}')
    calls, rest = parse_text_calls(text, NAMES)
    assert [(c.name, c.arguments) for c in calls] == [("get_weather", {"city": "São Paulo", "date": "2026-11-11"})]
    assert rest == "To answer the question, we need to get the weather forecast."


def test_other_shapes():
    calls, _ = parse_text_calls('[{"type":"create_event","title":"x","date":"2026-11-18"}]', NAMES)
    assert calls[0].name == "create_event" and calls[0].arguments == {"title": "x", "date": "2026-11-18"}
    calls, _ = parse_text_calls('```json\n{"function": {"name": "get_weather", "arguments": "{\\"city\\": \\"Rio\\"}"}}\n```',
                                NAMES)
    assert calls[0].arguments == {"city": "Rio"}
    calls, rest = parse_text_calls('1. {"name": "get_weather", "arguments": {"city": "A"}} '
                                   '2. {"name": "get_weather", "arguments": {"city": "B"}}', NAMES)
    assert [c.arguments["city"] for c in calls] == ["A", "B"]


def test_not_calls():
    for text in ['{"name": "Ana Souza", "email": "ana@example.com"}',          # a record, not a tool
                 '{"name": "Ana Souza", "parameters": {"x": 1}, "id": 3}',
                 '{"name": "Ana Souza", "parameters": {"x": 1}}',               # not a tool-like name
                 '[{"type":"get_weather","description":"Get the weather","parameters":'
                 '{"type":"object","properties":{"city":{"type":"string"}}}}]',  # an echoed spec
                 '{"name": "get_weather", "parameters": {"type": "object", "properties": {}}}',
                 'O total é {12} reais.', 'Sem JSON aqui.', '']:
        assert parse_text_calls(text, NAMES) == ([], text)


def test_a_call_to_an_invented_tool_is_kept_so_the_registry_can_say_so():
    calls, _ = parse_text_calls('{"name": "get_exchange_rate", "parameters": {"from_currency": "EUR"}}', NAMES)
    assert calls[0].name == "get_exchange_rate"
    reg = ToolRegistry()
    assert "unknown tool `get_exchange_rate`" in reg.call(calls[0].name, calls[0].arguments).error


def test_loop_runs_a_text_call_only_when_on():
    reg = ToolRegistry()
    seen = []
    reg.register(Tool("get_weather", "w", {"type": "object", "properties": {"city": {"type": "string"}},
                                          "required": ["city"]},
                      lambda city: seen.append(city) or {"city": city, "min_c": 17}))
    script = ['Vou ver.\n{"name": "get_weather", "parameters": {"city": "SP"}}', "A mínima é 17."]
    msgs = [{"role": "user", "content": "qual a mínima em SP?"}]
    r = run_agent(ScriptedModel(list(script)), reg, msgs, text_calls=True)
    assert r.content == "A mínima é 17." and seen == ["SP"]
    assert [e["names"] for e in r.trace.events if e["kind"] == "text_tool_calls"] == [["get_weather"]]
    assert r.messages[1]["content"] == "Vou ver." and r.messages[1]["tool_calls"]
    seen.clear()
    r = run_agent(ScriptedModel(list(script)), reg, msgs)
    assert r.content.startswith("Vou ver.") and seen == []
