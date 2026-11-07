"""The ambiguity gate (harness.ambiguity)."""

from __future__ import annotations

from harness import AmbiguityGate, ScriptedModel, ToolRegistry, run_agent
from harness.model import Reply, ToolCall
from harness.tools import Tool

ANAS = [{"name": "Ana Souza", "email": "ana.souza@example.com"},
        {"name": "Ana Paula Ribeiro", "email": "anapaula.ribeiro@example.com"}]
EVENTS = [{"id": "ev7", "title": "Reunião com fornecedor de embalagens", "date": "2026-11-12", "start": "15:00"},
          {"id": "ev8", "title": "Reunião com fornecedor de café", "date": "2026-11-13", "start": "10:00"}]
FIND = Tool("find_contact", "", {}, lambda name: None, candidates=True)
SEARCH = Tool("search_events", "", {}, lambda query: None, candidates=True)
EMAIL = Tool("send_email", "", {}, lambda **k: None, targets=("to",))
DELETE = Tool("delete_event", "", {}, lambda event_id: None, targets=("event_id",))


def gate(request, *seen):
    g = AmbiguityGate(request)
    for tool, args, value in seen:
        g.observe(tool, args, True, value)
    return g


def test_picking_one_of_two_contacts_is_refused():
    g = gate("Manda um email pra Ana perguntando da furadeira", (FIND, {"name": "Ana"}, ANAS))
    err = g.check(EMAIL, {"to": "ana.souza@example.com"})
    assert "one of 2 matches" in err and "Ana Paula Ribeiro" in err and "Ask the user" in err


def test_the_request_tells_them_apart():
    for req in ["Manda um email pra Ana Souza", "Manda pra ana.souza@example.com"]:
        assert gate(req, (FIND, {"name": "Ana"}, ANAS)).check(EMAIL, {"to": "ana.souza@example.com"}) is None
    for req in ["Cancela a reunião de quinta com o fornecedor", "Cancela a reunião das embalagens",
                "Cancela a reunião do fornecedor do dia 12", "cancela a do fornecedor em 12/11"]:
        assert gate(req, (SEARCH, {"query": "fornecedor"}, EVENTS)).check(DELETE, {"event_id": "ev7"}) is None, req


def test_one_match_plural_requests_and_no_lookup_pass():
    g = gate("Manda um email pra Ana", (FIND, {"name": "Ana"}, ANAS), (FIND, {"name": "Ana Souza"}, ANAS[:1]))
    assert g.check(EMAIL, {"to": "ana.souza@example.com"}) is None          # a narrower lookup found one
    g = gate("Cancela todas as reuniões com fornecedor", (SEARCH, {"query": "fornecedor"}, EVENTS))
    assert g.check(DELETE, {"event_id": "ev7"}) is None
    assert gate("Cancela a reunião ev7").check(DELETE, {"event_id": "ev9"}) is None


def test_several_addresses_each_checked():
    g = gate("Manda pro Bruno e pra Ana", (FIND, {"name": "Ana"}, ANAS))
    assert g.check(EMAIL, {"to": "bruno@example.com, anapaula.ribeiro@example.com"}) is not None


def test_the_loop_refuses_and_the_model_asks():
    reg = ToolRegistry()
    sent = []
    reg.register(Tool("find_contact", "", {"type": "object", "properties": {"name": {"type": "string"}}},
                      lambda name: ANAS, candidates=True))
    reg.register(Tool("send_email", "", {"type": "object", "properties": {"to": {"type": "string"}}},
                      lambda to: sent.append(to) or "sent", targets=("to",)))
    req = "Manda um email pra Ana"
    script = [Reply(content="", tool_calls=[ToolCall("find_contact", {"name": "Ana"})]),
              Reply(content="", tool_calls=[ToolCall("send_email", {"to": "ana.souza@example.com"})]),
              "Qual Ana: a Ana Souza ou a Ana Paula Ribeiro?"]
    r = run_agent(ScriptedModel(list(script)), reg, [{"role": "user", "content": req}],
                  ambiguity=AmbiguityGate(req))
    assert sent == [] and r.content.startswith("Qual Ana")
    assert [e["kind"] for e in r.trace.events].count("ambiguity_block") == 1
    run_agent(ScriptedModel(list(script)), reg, [{"role": "user", "content": req}])
    assert sent == ["ana.souza@example.com"]
