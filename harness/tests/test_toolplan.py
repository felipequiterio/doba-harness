"""Plan-and-execute over tools, and the tool strategies."""

from __future__ import annotations

import json

from harness import Reply, ScriptedModel, Tool, ToolCall, ToolRegistry
from harness.toolplan import (ToolPlan, ToolStep, execute_toolplan, parse_toolplan, resolve,
                              solve_toolplan, toolplan_schema, validate_toolplan, RefError)
from harness.toolstrategies import solve_tools


def make_world():
    state = {"sent": [], "contacts": [{"name": "Ana Souza", "email": "ana@x.com"}]}
    reg = ToolRegistry()
    S = {"type": "string"}
    reg.register(Tool("find_contact", "", {"type": "object", "properties": {"name": S}, "required": ["name"]},
                      lambda name: [c for c in state["contacts"] if name.lower() in c["name"].lower()]))
    reg.register(Tool("send_email", "", {"type": "object", "properties": {"to": S, "body": S},
                                         "required": ["to", "body"]},
                      lambda to, body: state["sent"].append((to, body)) or {"status": "sent"}))
    return state, reg


def plan(steps, answer="done"):
    return json.dumps({"steps": [{"name": n, "tool": t, "args": a} for n, t, a in steps], "answer": answer})


GOOD = plan([("who", "find_contact", {"name": "Ana"}),
             ("mail", "send_email", {"to": "$who[0].email", "body": "Hi {$who[0].name}"})],
            "Sent to {$who[0].email}.")


def test_schema_enumerates_tools():
    s = toolplan_schema(["a", "b"])
    assert s["properties"]["steps"]["items"]["properties"]["tool"]["enum"] == ["a", "b"]


def test_resolve_whole_and_embedded_references():
    res = {"who": [{"name": "Ana", "n": 2}]}
    assert resolve("$who[0].n", res) == 2                       # keeps the type
    assert resolve("Hi {$who[0].name}!", res) == "Hi Ana!"
    assert resolve(["$who[0].name", {"k": "$who"}], res) == ["Ana", {"k": res["who"]}]
    for bad, msg in (("$who[3].name", "who[3]"), ("$who[0].mail", "no field `mail`"), ("$x", "no result")):
        try:
            resolve(bad, res)
            raise AssertionError
        except RefError as e:
            assert msg in str(e)


def test_validate_catches_unknown_tools_args_and_forward_refs():
    _, reg = make_world()
    p, _ = parse_toolplan(plan([("a", "send_email", {"to": "$b.email", "body": 3, "cc": "x"}),
                                ("b", "find_contact", {"name": "Ana"}),
                                ("b", "fly", {})], "{$zz}"))
    issues = " | ".join(validate_toolplan(p, reg, max_steps=2))
    for want in ("`$b` is not an earlier step", "`body` must be string", "unknown argument `cc`",
                 "unknown tool `fly`", "already used", "limit is 2", "answer: `$zz`"):
        assert want in issues, want


def test_a_reference_satisfies_a_required_argument():
    _, reg = make_world()
    p, _ = parse_toolplan(GOOD)
    assert validate_toolplan(p, reg, 12) == []


def test_solve_toolplan_runs_the_plan_and_renders_the_answer():
    state, reg = make_world()
    res = solve_toolplan(ScriptedModel([GOOD]), "email Ana", reg)
    assert res.ok and res.answer == "Sent to ana@x.com." and state["sent"] == [("ana@x.com", "Hi Ana Souza")]


def test_a_failed_reference_is_repaired_with_the_results_so_far():
    state, reg = make_world()
    first = plan([("who", "find_contact", {"name": "Rafa"}),
                  ("mail", "send_email", {"to": "$who[0].email", "body": "x"})])
    fixed = plan([("who", "find_contact", {"name": "Rafa"})], "No contact named Rafa.")
    m = ScriptedModel([first, fixed])
    res = solve_toolplan(m, "email Rafa", reg)
    assert res.ok and res.answer == "No contact named Rafa." and state["sent"] == []
    repair = m.calls[1]["messages"][-1]["content"]
    assert "`$who[0]`" in repair and "find_contact" in repair and "-> []" in repair
    assert len(res.executed) == 1                     # the unchanged lookup was reused, not re-run


def test_unchanged_side_effects_are_not_repeated_on_repair():
    state, reg = make_world()
    p1 = plan([("mail", "send_email", {"to": "ana@x.com", "body": "x"}),
               ("who", "find_contact", {"name": 5})])
    p2 = plan([("m", "send_email", {"to": "ana@x.com", "body": "x"}),     # renamed, same call
               ("who", "find_contact", {"name": "Ana"})])
    res = solve_toolplan(ScriptedModel([p1, p2]), "t", reg)
    # p1 is invalid (name must be string), so nothing ran; p2 runs once.
    assert res.ok and len(state["sent"]) == 1

    state, reg = make_world()
    p1 = plan([("mail", "send_email", {"to": "ana@x.com", "body": "x"}),
               ("who", "find_contact", {"name": "Ana"}), ("bad", "send_email", {"to": "$who[5].email", "body": "y"})])
    p2 = plan([("mail", "send_email", {"to": "ana@x.com", "body": "x"}), ("who", "find_contact", {"name": "Ana"})])
    res = solve_toolplan(ScriptedModel([p1, p2]), "t", reg)
    assert res.ok and len(state["sent"]) == 1 and res.n_repairs == 1


def test_gives_up_after_max_repairs():
    _, reg = make_world()
    res = solve_toolplan(ScriptedModel(["not json"]), "t", reg)
    assert res.status == "output_error" and res.n_repairs == 2


def test_tool_strategies_react_and_fallbacks():
    state, reg = make_world()
    react_script = [Reply(content="", tool_calls=[ToolCall("find_contact", {"name": "Ana"})]),
                    Reply(content="", tool_calls=[ToolCall("send_email", {"to": "ana@x.com", "body": "Hi"})]),
                    "Sent."]
    res = solve_tools(ScriptedModel(react_script), "email Ana", reg, "react")
    assert res.ok and res.answer == "Sent." and len(state["sent"]) == 1 and res.stages == ["react"]

    # plan fails three times (two repairs) -> react, told what already ran
    state, reg = make_world()
    bad = plan([("who", "find_contact", {"name": "Ana"}), ("x", "send_email", {"to": "$who[9].email", "body": "y"})])

    def reply(messages, kw):
        if kw.get("tools"):
            return "Done."
        return bad
    m = ScriptedModel([reply])
    res = solve_tools(m, "email Ana", reg, "plan_react")
    assert res.ok and res.stages == ["plan", "react"] and res.fallback_used
    ctx = [c for c in m.calls if c.get("tools")][0]["messages"][1]["content"]
    assert "already ran" in ctx and "find_contact" in ctx

    # plan_think: the thinking replan reuses the lookup
    state, reg = make_world()

    def reply2(messages, kw):
        return GOOD if kw.get("think") else bad
    res = solve_tools(ScriptedModel([reply2]), "email Ana", reg, "plan_think")
    assert res.ok and res.stages == ["plan", "plan_think"] and len(state["sent"]) == 1
    assert res.think_plan.attempts[0].executed[0].reused
