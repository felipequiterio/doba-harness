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


# --- v2: context, plurals, position, listings ------------------------------------

from datetime import date

TODAY = date(2026, 11, 10)          # a Tuesday
BRUNOS = [{"name": "Bruno Lima", "email": "bruno.lima@example.com"},
          {"name": "Bruno Carvalho", "email": "bruno.carvalho@example.com"}]
LUNCH = [{"id": "ev3", "title": "Almoço com Bruno", "date": "2026-11-12", "start": "12:00", "attendees": ["Bruno Lima"]}]
CLASSES = [{"id": f"ev{i}", "title": "Aula de inglês", "date": d, "start": "19:00"}
           for i, d in ((7, "2026-11-11"), (8, "2026-11-13"), (9, "2026-11-18"), (10, "2026-11-20"))]
TASKS = [{"id": "t1", "title": "Pagar aluguel", "due": "2026-11-15"},
         {"id": "t5", "title": "Pagar boleto da academia", "due": "2026-11-12"},
         {"id": "t6", "title": "Pagar boleto do condomínio", "due": "2026-11-14"}]
LIST_EVENTS = Tool("list_events", "", {}, lambda date: None, candidates=True)
LIST_TASKS = Tool("list_tasks", "", {}, lambda: None, candidates=True)
DONE = Tool("complete_task", "", {}, lambda task_id: None, targets=("task_id",))


def gate2(request, *seen):
    g = AmbiguityGate(request, today=TODAY)
    for tool, value in seen:
        g.observe(tool, {}, True, value)
    return g


def test_another_result_the_request_is_about_pins_the_match():
    req = "Manda um email pro Bruno que vai almoçar comigo na quinta perguntando do japonês"
    assert gate2(req, (FIND, BRUNOS)).check(EMAIL, {"to": "bruno.lima@example.com"}) is not None   # a guess
    g = gate2(req, (FIND, BRUNOS), (SEARCH, LUNCH))
    assert g.check(EMAIL, {"to": "bruno.lima@example.com"}) is None
    assert g.check(EMAIL, {"to": "bruno.carvalho@example.com"}) is not None


def test_relative_dates_plurals_and_position():
    req = "Semana que vem eu tô de férias. Tira da agenda as aulas de inglês de lá, as dessa semana pode deixar."
    assert gate2(req, (SEARCH, CLASSES)).check(DELETE, {"event_id": "ev9"}) is None
    req = "A aula de inglês de amanhã foi cancelada, tira da agenda"
    g = gate2(req, (SEARCH, CLASSES))
    assert g.check(DELETE, {"event_id": "ev7"}) is None and g.check(DELETE, {"event_id": "ev8"}) is not None
    req = "Cancela a última aula de inglês"
    g = gate2(req, (SEARCH, CLASSES))
    assert g.check(DELETE, {"event_id": "ev10"}) is None and g.check(DELETE, {"event_id": "ev9"}) is not None


def test_listings_count_only_the_items_the_request_is_about():
    req = "Paguei o boleto agora, pode dar baixa na tarefa"
    assert "Pagar boleto da academia" in gate2(req, (LIST_TASKS, TASKS)).check(DONE, {"task_id": "t5"})
    req = "Paguei o boleto da academia, pode dar baixa"
    assert gate2(req, (LIST_TASKS, TASKS)).check(DONE, {"task_id": "t5"}) is None
    req = "Paguei o aluguel, dá baixa"
    assert gate2(req, (LIST_TASKS, TASKS)).check(DONE, {"task_id": "t1"}) is None


def test_a_name_inside_an_event_is_not_a_match_for_an_address():
    g = gate2("Manda um email pro Bruno do almoço", (LIST_EVENTS, LUNCH + [{"id": "ev4", "title": "Daily",
                                                                           "attendees": ["Bruno Lima"]}]))
    assert g.check(EMAIL, {"to": "Bruno Lima"}) is None
