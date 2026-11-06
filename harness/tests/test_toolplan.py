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


# --- respond and segments -----------------------------------------------------

from harness.toolplan import ToolPlanConfig  # noqa: E402


def test_schema_variants():
    s = toolplan_schema(["a"], answer=False, more=True)
    assert s["required"] == ["steps", "more"] and "answer" not in s["properties"]


def test_respond_writes_the_answer_after_the_steps_ran():
    state, reg = make_world()
    p = json.dumps({"steps": [{"name": "who", "tool": "find_contact", "args": {"name": "Ana"}}]})
    m = ScriptedModel([p, "Ana's email is ana@x.com."])
    res = solve_toolplan(m, "what is Ana's email?", reg, config=ToolPlanConfig(respond=True))
    assert res.ok and res.responded and res.answer == "Ana's email is ana@x.com."
    assert "answer" not in m.calls[0]["format"]["properties"]
    respond = m.calls[1]["messages"][-1]["content"]
    assert m.calls[1].get("format") is None
    assert 'find_contact({"name": "Ana"}) -> [{"name": "Ana Souza", "email": "ana@x.com"}]' in respond


def test_respond_says_when_no_tool_ran():
    _, reg = make_world()
    m = ScriptedModel([json.dumps({"steps": []}), "I did not send anything."])
    res = solve_toolplan(m, "email Ana", reg, config=ToolPlanConfig(respond=True))
    assert res.ok and "No tool was called." in m.calls[1]["messages"][-1]["content"]


def test_segments_see_results_and_refer_to_earlier_steps():
    state, reg = make_world()
    seg1 = json.dumps({"steps": [{"name": "who", "tool": "find_contact", "args": {"name": "Ana"}}],
                       "more": True})
    seg2 = json.dumps({"steps": [{"name": "mail", "tool": "send_email",
                                  "args": {"to": "$who[0].email", "body": "Hi"}}], "more": False})
    m = ScriptedModel([seg1, seg2, "Sent."])
    cfg = ToolPlanConfig(respond=True, max_segments=3)
    res = solve_toolplan(m, "email Ana", reg, config=cfg)
    assert res.ok and res.answer == "Sent." and state["sent"] == [("ana@x.com", "Hi")]
    assert res.n_segments == 2 and [a.role for a in res.attempts] == ["plan", "replan"]
    nxt = m.calls[1]["messages"][-1]["content"]
    assert "ana@x.com" in nxt and "do not repeat" in nxt
    assert len(res.executed) == 2 and set(res.results) == {"who", "mail"}


def test_a_name_from_an_earlier_segment_cannot_be_reused():
    _, reg = make_world()
    seg1 = json.dumps({"steps": [{"name": "who", "tool": "find_contact", "args": {"name": "Ana"}}], "more": True})
    dup = json.dumps({"steps": [{"name": "who", "tool": "find_contact", "args": {"name": "Bo"}}], "more": False})
    ok = json.dumps({"steps": [], "more": False})
    m = ScriptedModel([seg1, dup, ok, "done"])
    res = solve_toolplan(m, "t", reg, config=ToolPlanConfig(respond=True, max_segments=3))
    assert res.ok and [a.role for a in res.attempts] == ["plan", "replan", "repair"]
    assert "already used" in m.calls[2]["messages"][-1]["content"]


def test_segment_budget_ends_the_plan():
    _, reg = make_world()
    more = json.dumps({"steps": [], "more": True})
    m = ScriptedModel([more, more, "ok"])
    res = solve_toolplan(m, "t", reg, config=ToolPlanConfig(respond=True, max_segments=2))
    assert res.ok and res.n_segments == 2 and len(m.calls) == 3


def test_segments_without_respond_use_the_last_answer_template():
    _, reg = make_world()
    seg1 = json.dumps({"steps": [{"name": "who", "tool": "find_contact", "args": {"name": "Ana"}}],
                       "more": True, "answer": "ignored"})
    seg2 = json.dumps({"steps": [], "more": False, "answer": "It is {$who[0].email}."})
    res = solve_toolplan(ScriptedModel([seg1, seg2]), "t", reg, config=ToolPlanConfig(max_segments=2))
    assert res.ok and res.answer == "It is ana@x.com." and not res.responded


def test_plan_variants_in_solve_tools():
    state, reg = make_world()
    seg1 = json.dumps({"steps": [{"name": "who", "tool": "find_contact", "args": {"name": "Ana"}}], "more": True})
    seg2 = json.dumps({"steps": [{"name": "m", "tool": "send_email",
                                  "args": {"to": "$who[0].email", "body": "x"}}], "more": False})
    res = solve_tools(ScriptedModel([seg1, seg2, "Sent."]), "email Ana", reg, "adaptive")
    assert res.ok and res.stages == ["plan"] and res.answer == "Sent." and len(state["sent"]) == 1
    _, reg = make_world()
    m = ScriptedModel([json.dumps({"steps": []}), "Nothing to do."])
    res = solve_tools(m, "hi", reg, "plan_respond")
    assert res.ok and "more" not in m.calls[0]["format"]["properties"]


# --- grounding -----------------------------------------------------------------

from harness.grounding import Grounding, atoms  # noqa: E402


def grounded_world():
    state, reg = make_world()
    reg.tools["send_email"].grounded = ("to",)
    return state, reg


def test_atoms_and_check():
    assert atoms("a@x.com, b@y.com;c@z") == ["a@x.com", "b@y.com", "c@z"]
    g = Grounding.from_texts(["email Ana"])
    g.add([{"email": "Ana@X.com"}])
    assert g.check(["to"], {"to": "ana@x.com"}) is None
    err = g.check(["to"], {"to": "ana@x.com, rafa@x.com"})
    assert "'rafa@x.com'" in err and "'ana@x.com'" not in err


def test_react_cannot_email_an_invented_address():
    state, reg = grounded_world()
    script = [Reply(content="", tool_calls=[ToolCall("find_contact", {"name": "Rafa"})]),
              Reply(content="", tool_calls=[ToolCall("send_email", {"to": "rafa@x.com", "body": "hi"})]),
              "I could not find Rafa."]
    m = ScriptedModel(script)
    res = solve_tools(m, "email Rafa", reg, "react")
    assert state["sent"] == [] and res.answer == "I could not find Rafa."
    tool_msgs = [x["content"] for x in m.calls[2]["messages"] if x["role"] == "tool"]
    assert "did not come from the request" in tool_msgs[-1]


def test_an_address_from_the_request_or_a_result_is_allowed():
    state, reg = grounded_world()
    script = [Reply(content="", tool_calls=[ToolCall("send_email", {"to": "bo@y.com", "body": "hi"})]), "Sent."]
    solve_tools(ScriptedModel(script), "email bo@y.com", reg, "react")
    assert state["sent"] == [("bo@y.com", "hi")]
    state, reg = grounded_world()
    res = solve_toolplan(ScriptedModel([GOOD]), "email Ana", reg)        # via $who[0].email
    assert res.ok and len(state["sent"]) == 1


def test_a_plan_with_an_invented_address_is_repaired():
    state, reg = grounded_world()
    bad = plan([("mail", "send_email", {"to": "rafa@x.com", "body": "x"})])
    fixed = plan([("who", "find_contact", {"name": "Rafa"})], "No contact named Rafa.")
    m = ScriptedModel([bad, fixed])
    res = solve_toolplan(m, "email Rafa", reg)
    assert res.ok and state["sent"] == [] and "did not come from" in m.calls[1]["messages"][-1]["content"]
    state, reg = grounded_world()
    res = solve_toolplan(ScriptedModel([bad]), "email Rafa", reg, config=ToolPlanConfig(grounding=False))
    assert res.ok and len(state["sent"]) == 1                            # off: old behaviour


# --- a reply when the plan gives up ---------------------------------------------

def _always(bad_plan, reply):
    def f(messages, kw):
        return bad_plan if kw.get("format") else reply
    return f


def test_a_plan_that_gives_up_still_replies():
    state, reg = grounded_world()
    bad = plan([("who", "find_contact", {"name": "Rafa"}),
                ("mail", "send_email", {"to": "rafa@x.com", "body": "x"})])
    m = ScriptedModel([_always(bad, "Não encontrei o Rafa; não enviei nada.")])
    res = solve_toolplan(m, "email Rafa", reg)
    assert res.status == "exec_error" and res.responded and state["sent"] == []
    assert res.answer == "Não encontrei o Rafa; não enviei nada."
    prompt = m.calls[-1]["messages"][-1]["content"]
    assert m.calls[-1].get("format") is None
    assert "WAS NOT COMPLETED" in prompt and "did not come from" in prompt and "find_contact" in prompt
    assert res.trace.calls[-1].role == "toolgiveup"


def test_no_give_up_reply_when_off_or_before_a_fallback():
    _, reg = grounded_world()
    bad = plan([("mail", "send_email", {"to": "rafa@x.com", "body": "x"})])
    m = ScriptedModel([_always(bad, "never")])
    res = solve_toolplan(m, "t", reg, config=ToolPlanConfig(reply_on_failure=False))
    assert res.answer is None and not res.responded and len(m.calls) == 3

    def reply(messages, kw):
        if kw.get("tools"):
            return "Could not find Rafa."
        return bad if kw.get("format") else "GIVE-UP REPLY"
    m = ScriptedModel([reply])
    res = solve_tools(m, "email Rafa", reg, "plan_react")
    assert res.stages == ["plan", "react"] and res.answer == "Could not find Rafa."
    assert not any(c.role == "toolgiveup" for c in res.trace.calls)
