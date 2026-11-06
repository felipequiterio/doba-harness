"""Plan-and-execute over tools: `program`, but each step is a tool call.

The model writes the whole plan before any tool runs:

    {"steps": [{"name": "who", "tool": "find_contact", "args": {"name": "Ana"}},
               {"name": "mail", "tool": "send_email",
                "args": {"to": "$who.email", "subject": "Lunch", "body": "Free at 1?"}}],
     "answer": "Sent to {$who.email}."}

An argument that is exactly `$step`, `$step.field` or `$step[0].field` is
replaced by that part of an earlier result (any type); `{$step.field}` inside
a longer string is replaced by its text. `answer` is the reply to the user,
with the same `{$...}` references.

Like `program`: the plan is validated before anything runs (known tool,
argument names and types, references to earlier steps only, step budget),
executed in order, and any problem (a bad plan, a tool error, a reference
into an empty list) goes back to the model with the results so far, for a
bounded repair. Tools have side effects, so a repaired plan does not re-run
the steps it kept unchanged: the longest unchanged prefix of already-run
steps reuses their results.

By default the plan cannot decide from a result it has not seen yet ("if
the slot is taken, pick another"), and its `answer` is written before any
tool ran. Two options in `ToolPlanConfig` lift that:

    respond=True      the plan has no `answer`; after the steps run, one more
                      call sees the calls and their results and writes the
                      reply (no number or claim written blind).
    max_segments=N    the plan may end with `"more": true`: its steps run,
                      the model sees their results and plans the next
                      segment, which may refer to any earlier step. At most
                      N segments, each validated and repaired on its own.

With both, the plan is written in as few rounds as the request allows: one
for a request fully specified up front, more where a result decides what
comes next.

When a plan gives up (still invalid or failing after its repairs), one reply
call still tells the user what was done, what was not, and why
(`reply_on_failure`, on by default; off for the first stage of a strategy
with a fallback). The status stays the failure.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Optional, Sequence

from .grounding import Grounding
from .model import Model, Reply
from .tools import ToolRegistry, check_args
from .trace import Trace

SYSTEM = ("You complete a request by writing a PLAN: an ordered list of tool calls that the "
          "system runs for you, then a reply to the user. You do not see any result while "
          "you plan, so a step can only use the results of earlier steps through references.")

_REF = r"\$([A-Za-z_][A-Za-z0-9_]*)((?:\.[A-Za-z_][A-Za-z0-9_]*|\[\d+\])*)"
_WHOLE_RE = re.compile(rf"^{_REF}$")
_EMBED_RE = re.compile(r"\{" + _REF + r"\}")
_PATH_RE = re.compile(r"\.([A-Za-z_][A-Za-z0-9_]*)|\[(\d+)\]")


@dataclass
class ToolPlanConfig:
    max_steps: int = 12
    max_repairs: int = 2
    plan_think: Optional[bool] = False
    repair_think: Optional[bool] = False
    plan_max_tokens: int = 4096
    repair_max_tokens: int = 4096
    temperature: float = 0.2
    structured: bool = True
    max_result_chars: int = 600       # per result, in a repair or next-segment prompt
    respond: bool = False             # write the reply after the steps run, from their results
    max_segments: int = 1             # >1: a plan may stop at "more": true and plan the rest after
    respond_think: Optional[bool] = False
    respond_max_tokens: int = 1024
    respond_max_result_chars: int = 2000
    grounding: bool = True            # check tools' `grounded` args (harness.grounding)
    reply_on_failure: bool = True     # when the plan gives up, still write a reply from what ran

    @property
    def segmented(self) -> bool:
        return self.max_segments > 1


def toolplan_schema(tool_names: Sequence[str], *, answer: bool = True, more: bool = False) -> dict[str, Any]:
    step = {"type": "object",
            "properties": {"name": {"type": "string"},
                           "tool": {"type": "string", "enum": list(tool_names)},
                           "args": {"type": "object"}},
            "required": ["name", "tool", "args"], "additionalProperties": False}
    props: dict[str, Any] = {"steps": {"type": "array", "items": step}}
    if more:
        props["more"] = {"type": "boolean"}
    if answer:
        props["answer"] = {"type": "string"}
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


@dataclass
class ToolStep:
    name: str
    tool: str
    args: dict[str, Any]

    def key(self) -> str:
        """Identity for reuse: the call itself, not the name it is stored under."""
        return json.dumps([self.tool, self.args], sort_keys=True, default=str)


@dataclass
class ToolPlan:
    steps: list[ToolStep]
    answer: str
    more: Optional[bool] = None        # None: the plan had no "more" field

    def to_json(self, answer: bool = True) -> str:
        d: dict[str, Any] = {"steps": [{"name": s.name, "tool": s.tool, "args": s.args} for s in self.steps]}
        if self.more is not None:
            d["more"] = self.more
        if answer:
            d["answer"] = self.answer
        return json.dumps(d)


@dataclass
class Executed:
    step: ToolStep
    ok: bool
    value: Any = None
    error: Optional[str] = None
    reused: bool = False
    called: bool = True     # False: a reference failed, so the tool was never called


@dataclass
class ToolPlanAttempt:
    role: str
    plan: Optional[ToolPlan]
    issues: list[str]
    executed: list[Executed] = field(default_factory=list)
    reply: str = ""
    segment: int = 0


@dataclass
class ToolPlanResult:
    status: str                         # ok | invalid | exec_error | output_error | model_error
    answer: Optional[str]
    plan: Optional[ToolPlan]
    results: dict[str, Any]
    attempts: list[ToolPlanAttempt]
    trace: Trace
    error: Optional[str] = None
    responded: bool = False             # the answer came from the post-execution reply call

    @property
    def n_segments(self) -> int:
        return 1 + max((a.segment for a in self.attempts), default=0)

    @property
    def ok(self) -> bool:
        return self.status == "ok"

    @property
    def n_repairs(self) -> int:
        return sum(1 for a in self.attempts if a.role == "repair")

    @property
    def executed(self) -> list[Executed]:
        """Every tool call that really ran, across attempts (reused ones once)."""
        return [e for a in self.attempts for e in a.executed if e.called and not e.reused]

    def render(self) -> str:
        out = []
        for n, a in enumerate(self.attempts, 1):
            out.append(f"== attempt {n} ({a.role}, segment {a.segment + 1}) ==")
            if a.plan is None:
                out.append(f"reply: {a.reply[:1500]}")
            else:
                ran = {e.step.name: e for e in a.executed}
                for i, s in enumerate(a.plan.steps, 1):
                    e = ran.get(s.name)
                    res = ("" if e is None else
                           f"  =>  {_short(e.value, 200)}" + (" (reused)" if e.reused else "") if e.ok
                           else f"  =>  ERROR {e.error}")
                    out.append(f"  [{i}] {s.name} = {s.tool}({json.dumps(s.args, default=str)}){res}")
                if a.plan.more is not None:
                    out.append(f"  more: {a.plan.more}")
                if a.plan.answer:
                    out.append(f"  answer: {a.plan.answer}")
            out += [f"  ! {i}" for i in a.issues]
        if self.responded:
            out.append("== reply written after the steps ran" + (" (the plan gave up)" if not self.ok else ""))
        out.append(f"== {self.status}: answer={self.answer!r}" + (f" error={self.error}" if self.error else ""))
        return "\n".join(out)


def _short(v: Any, n: int) -> str:
    t = v if isinstance(v, str) else json.dumps(v, default=str)
    return t if len(t) <= n else t[:n] + "…"


def parse_toolplan(text: str, truncated: bool = False) -> tuple[Optional[ToolPlan], list[str]]:
    if truncated:
        return None, ["your output was cut off at the token limit. Write a shorter plan."]
    try:
        data = json.loads((text or "").strip())
    except json.JSONDecodeError:
        t = text or ""
        i, j = t.find("{"), t.rfind("}")
        try:
            data = json.loads(t[i:j + 1]) if 0 <= i < j else None
        except json.JSONDecodeError:
            data = None
    if not isinstance(data, dict):
        return None, ['your reply was not a JSON object {"steps": [...], "answer": "..."}.']
    issues: list[str] = []
    steps: list[ToolStep] = []
    for n, s in enumerate(data.get("steps") or [], 1):
        if not isinstance(s, dict) or not isinstance(s.get("tool"), str):
            issues.append(f"step {n} must be an object with name, tool and args.")
            continue
        args = s.get("args")
        steps.append(ToolStep(str(s.get("name") or f"step{n}"), s["tool"], args if isinstance(args, dict) else {}))
        if args is not None and not isinstance(args, dict):
            issues.append(f"step {n} `{s.get('name')}`: args must be an object.")
    answer = data.get("answer")
    more = data.get("more")
    return ToolPlan(steps, answer if isinstance(answer, str) else "",
                    bool(more) if more is not None else None), issues


def _refs_in(v: Any) -> list[str]:
    """Step names a value refers to."""
    if isinstance(v, str):
        m = _WHOLE_RE.match(v)
        return [m.group(1)] if m else [g[0] for g in _EMBED_RE.findall(v)]
    if isinstance(v, list):
        return [r for x in v for r in _refs_in(x)]
    if isinstance(v, dict):
        return [r for x in v.values() for r in _refs_in(x)]
    return []


def validate_toolplan(plan: ToolPlan, registry: ToolRegistry, max_steps: int,
                      known: Iterable[str] = ()) -> list[str]:
    """`known`: step names from earlier segments, which the plan may refer to."""
    issues: list[str] = []
    if len(plan.steps) > max_steps:
        issues.append(f"the plan has {len(plan.steps)} steps; the limit is {max_steps}.")
    seen: set[str] = set(known)
    for n, s in enumerate(plan.steps, 1):
        where = f"step {n} `{s.name}`"
        if not s.name.isidentifier():
            issues.append(f"{where}: the name must be letters, digits and _.")
        elif s.name in seen:
            issues.append(f"{where}: the name is already used by an earlier step.")
        tool = registry.tools.get(s.tool)
        if tool is None:
            issues.append(f"{where}: unknown tool `{s.tool}`; available: {', '.join(registry.names)}.")
        else:
            literal = {k: v for k, v in s.args.items() if not _refs_in(v)}
            errs = check_args(tool.parameters, literal)
            props = tool.parameters.get("properties") or {}
            errs = [e for e in errs if not (e.startswith("missing required argument")
                                            and e.split("`")[1] in s.args)]
            errs += [f"unknown argument `{k}`; expected one of {sorted(props)}"
                     for k in s.args if k not in literal and k not in props]
            issues += [f"{where}: {e}." for e in errs]
        for r in _refs_in(s.args):
            if r not in seen:
                issues.append(f"{where}: `${r}` is not an earlier step.")
        seen.add(s.name)
    for r in _refs_in(plan.answer):
        if r not in seen:
            issues.append(f"answer: `${r}` is not a step.")
    return issues


class RefError(Exception):
    pass


def _lookup(name: str, path: str, results: Mapping[str, Any]) -> Any:
    if name not in results:
        raise RefError(f"`${name}` has no result")
    v = results[name]
    walked = "$" + name
    for key, idx in _PATH_RE.findall(path):
        if key:
            if not isinstance(v, dict) or key not in v:
                fields = sorted(v) if isinstance(v, dict) else type(v).__name__
                raise RefError(f"`{walked}` has no field `{key}` (it has {fields})")
            v = v[key]
            walked += "." + key
        else:
            i = int(idx)
            if not isinstance(v, list) or i >= len(v):
                raise RefError(f"`{walked}[{i}]`: `{walked}` is {_short(v, 120)}")
            v = v[i]
            walked += f"[{i}]"
    return v


def resolve(v: Any, results: Mapping[str, Any]) -> Any:
    if isinstance(v, str):
        m = _WHOLE_RE.match(v)
        if m:
            return _lookup(m.group(1), m.group(2), results)

        def sub(m: re.Match) -> str:
            x = _lookup(m.group(1), m.group(2), results)
            return x if isinstance(x, str) else json.dumps(x, default=str)
        return _EMBED_RE.sub(sub, v)
    if isinstance(v, list):
        return [resolve(x, results) for x in v]
    if isinstance(v, dict):
        return {k: resolve(x, results) for k, x in v.items()}
    return v


def execute_toolplan(plan: ToolPlan, registry: ToolRegistry, reusable: Sequence[Executed] = (),
                     prior: Optional[Mapping[str, Any]] = None, grounding: Optional[Grounding] = None
                     ) -> tuple[list[Executed], dict[str, Any], Optional[str]]:
    """Run the steps in order. The longest prefix equal to `reusable` (steps
    that already ran and succeeded) is not re-run. `prior`: results of
    earlier segments, available to references (and returned with the new ones)."""
    results: dict[str, Any] = dict(prior or {})
    done: list[Executed] = []
    prefix = True
    for n, s in enumerate(plan.steps, 1):
        if prefix and n <= len(reusable) and reusable[n - 1].ok and reusable[n - 1].step.key() == s.key():
            r = reusable[n - 1]
            if grounding is not None:
                grounding.add(r.value)
            done.append(Executed(s, True, r.value, reused=True))
            results[s.name] = r.value
            continue
        prefix = False
        try:
            args = resolve(s.args, results)
        except RefError as e:
            done.append(Executed(s, False, error=str(e), called=False))
            return done, results, f"step {n} `{s.name}`: {e}."
        r = registry.call(s.tool, args, grounding=grounding)
        done.append(Executed(s, r.ok, r.value, r.error))
        if not r.ok:
            return done, results, f"step {n} `{s.name}` ({s.tool}): {r.error}."
        results[s.name] = r.value
    return done, results, None


def catalogue(registry: ToolRegistry) -> str:
    lines = []
    for t in registry.tools.values():
        props = t.parameters.get("properties") or {}
        req = set(t.parameters.get("required") or [])
        args = ", ".join(f"{k}{'' if k in req else '?'}: {p.get('type', 'any')}" for k, p in props.items())
        lines.append(f"- {t.name}({args}): {t.description}")
    return "\n".join(lines)


_EXAMPLE_STEPS = [{"name": "who", "tool": "find_contact", "args": {"name": "Ana"}},
                  {"name": "mail", "tool": "send_email",
                   "args": {"to": "$who.email", "subject": "Lunch", "body": "Are you free at 1?"}}]
EXAMPLE = json.dumps({"steps": _EXAMPLE_STEPS, "answer": "Sent to {$who.email}."})

RESPOND_SYSTEM = ("You write the reply to the user after their request was handled by tool calls. "
                  "Use only what the calls listed below did and returned. If something the request "
                  "asked for was not done, or a call failed, say so plainly. Never invent data. "
                  "Reply briefly, in the language of the request.")


def system_prompt(cfg: ToolPlanConfig) -> str:
    if not cfg.respond and not cfg.segmented:
        return SYSTEM
    s = "You complete a request by writing a PLAN: an ordered list of tool calls that the system runs for you"
    s += (". After they run, you write the reply to the user from their results." if cfg.respond
          else ", then a reply to the user.")
    s += " You do not see results while you write a plan, so a step uses earlier results through references."
    if cfg.segmented:
        s += (' When what to do next depends on a result you have not seen, end the plan there with '
              '"more": true: its steps run, you see their results, and you plan the rest.')
    return s


def toolplan_prompt(request: str, registry: ToolRegistry, *, context: str = "",
                    notes: Sequence[str] = (), respond: bool = False, segmented: bool = False) -> str:
    rules = ["A step's args may refer to an earlier step's result: \"$name\" (the whole result), "
             "\"$name.field\", \"$name[0].field\". Inside a longer text write {$name.field}.",
             "Step names are new: letters, digits and _."]
    if respond:
        rules.append("An action is done only if a step does it: plan every call the request needs. "
                     "You write the reply to the user later, from the results, so the plan has no answer.")
    else:
        rules.append('"answer" is your reply to the user. It may use {$name.field} references. If the '
                     'request needs no tool, use an empty steps list.')
    if segmented:
        rules.append('"more": true means "run these steps and show me the results; I will plan the '
                     'rest". Use it when the next call depends on a result you cannot predict (which '
                     'item matches, whether something exists or is free, a value you must read). '
                     'Use "more": false when the steps finish the request.')
    rules += list(notes)
    example: dict[str, Any] = {"steps": _EXAMPLE_STEPS}
    if segmented:
        example["more"] = False
    if not respond:
        example["answer"] = "Sent to {$who.email}."
    return (f"REQUEST:\n{request.strip()}\n\n"
            + (f"{context.strip()}\n\n" if context.strip() else "")
            + f"TOOLS:\n{catalogue(registry)}\n\n"
            + "RULES:\n" + "\n".join(f"- {r}" for r in rules) + "\n\n"
            + f"Example of the format (not this request):\n{json.dumps(example)}\n\n"
            + "Reply with the JSON plan only.")


def _call_line(e: Executed, max_chars: int, name: bool = True) -> str:
    call = (f"{e.step.name} = " if name else "") + f"{e.step.tool}({json.dumps(e.step.args, default=str)})"
    return f"- {call} -> " + (_short(e.value, max_chars) if e.ok else f"ERROR {e.error}")


def _repair_prompt(issues: Sequence[str], executed: Sequence[Executed], max_chars: int) -> str:
    lines = ["Your plan has problems:"] + [f"- {i}" for i in issues]
    ok = [e for e in executed if e.ok]
    if ok:
        lines += ["", "Steps that already ran, with their results (keep them unchanged and they "
                      "will not run again):"]
        lines += [_call_line(e, max_chars) for e in ok]
    lines += ["", "Reply with the corrected COMPLETE plan as JSON, in the same format."]
    return "\n".join(lines)


def _next_prompt(executed: Sequence[Executed], max_chars: int) -> str:
    lines = ["These steps ran (their effects are done; do not repeat them):"]
    lines += [_call_line(e, max_chars) for e in executed] or ["- (no steps)"]
    lines += ["", "Plan the next steps, in the same JSON format. You may refer to any earlier step "
                  'by name; new step names must be unused. Set "more": false when these steps '
                  "finish the request (an empty steps list if nothing is left to do)."]
    return "\n".join(lines)


def respond_prompt(request: str, executed: Sequence[Executed], *, notes: Sequence[str] = (),
                   max_chars: int = 2000, failure: Optional[str] = None) -> str:
    """`failure`: why the plan gave up, when it did. The reply then says what
    was done, what was not, and why."""
    calls = [_call_line(e, max_chars, name=False) for e in executed] or ["No tool was called."]
    tail = ("Write the reply to the user." if failure is None else
            "THE REQUEST WAS NOT COMPLETED. The plan stopped with this problem:\n"
            f"{failure}\n\nWrite the reply to the user: say plainly what was done (only the "
            "calls above), what was not, and why, in words the user understands. If something "
            "they named could not be found, say so.")
    return (f"REQUEST:\n{request.strip()}\n\n"
            + ("".join(f"{n}\n" for n in notes) + "\n" if notes else "")
            + "CALLS THAT RAN, in order:\n" + "\n".join(calls) + "\n\n" + tail)


def _respond(model: Model, request: str, out: "ToolPlanResult", cfg: ToolPlanConfig,
             notes: Sequence[str], trace: Trace, failure: Optional[str] = None) -> None:
    """The post-execution reply call; fills `out.answer` (or marks a model error)."""
    msgs = [{"role": "system", "content": RESPOND_SYSTEM},
            {"role": "user", "content": respond_prompt(request, out.executed, notes=notes,
                                                       max_chars=cfg.respond_max_result_chars,
                                                       failure=failure)}]
    try:
        reply = model.chat(msgs, think=cfg.respond_think, temperature=cfg.temperature,
                           max_tokens=cfg.respond_max_tokens)
    except Exception as e:
        trace.event("model_error", role="respond", error=repr(e))
        if failure is None:
            out.status, out.error = "model_error", repr(e)
        return
    trace.add_call("toolrespond" if failure is None else "toolgiveup", reply, messages=msgs,
                   think=cfg.respond_think, num_ctx=getattr(model, "num_ctx", None))
    out.answer = (reply.content or "").strip() or None
    out.responded = True


def solve_toolplan(model: Model, request: str, registry: ToolRegistry, *,
                   config: Optional[ToolPlanConfig] = None, context: str = "",
                   notes: Sequence[str] = (), reusable: Sequence[Executed] = (),
                   system: Optional[str] = None, trace: Optional[Trace] = None) -> ToolPlanResult:
    """`reusable`: successful calls from an earlier run, not repeated when the
    new plan starts with them."""
    cfg = config or ToolPlanConfig()
    trace = trace or Trace()
    convo = [{"role": "system", "content": system or system_prompt(cfg)},
             {"role": "user", "content": toolplan_prompt(request, registry, context=context, notes=notes,
                                                         respond=cfg.respond, segmented=cfg.segmented)}]
    attempts: list[ToolPlanAttempt] = []
    reuse = list(reusable)
    schema = (toolplan_schema(registry.names, answer=not cfg.respond, more=cfg.segmented)
              if cfg.structured else None)
    results: dict[str, Any] = {}
    plan: Optional[ToolPlan] = None
    answer: Optional[str] = None
    # Provenance (harness.grounding): the request, context and notes, then every result.
    ground = Grounding.from_texts([request, context, *notes]) if cfg.grounding else None
    for seg in range(cfg.max_segments):
        last_seg = seg + 1 == cfg.max_segments
        base = list(convo)
        messages = list(base)
        kind = "invalid"
        seg_executed: list[Executed] = []
        for n in range(cfg.max_repairs + 1):
            role = ("plan" if seg == 0 else "replan") if n == 0 else "repair"
            think = cfg.plan_think if n == 0 else cfg.repair_think
            try:
                reply: Reply = model.chat(messages, format=schema, think=think, temperature=cfg.temperature,
                                          max_tokens=cfg.plan_max_tokens if n == 0 else cfg.repair_max_tokens)
            except Exception as e:
                trace.event("model_error", role=role, error=repr(e))
                last = attempts[-1].plan if attempts else None
                return ToolPlanResult("model_error", None, last, results, attempts, trace, error=repr(e))
            trace.add_call(f"tool{role}", reply, messages=messages, think=think,
                           num_ctx=getattr(model, "num_ctx", None))
            plan, issues = parse_toolplan(reply.content, reply.truncated)
            executed: list[Executed] = []
            seg_results: dict[str, Any] = {}
            kind = "invalid"
            if plan is not None and not issues:
                issues = validate_toolplan(plan, registry, cfg.max_steps, known=results)
                if not issues:
                    executed, seg_results, err = execute_toolplan(plan, registry, reuse, prior=results,
                                                                  grounding=ground)
                    final = last_seg or not (cfg.segmented and plan.more)
                    if err:
                        issues, kind = [err], "exec_error"
                    elif final and not cfg.respond:
                        try:
                            answer = resolve(plan.answer, seg_results)
                        except RefError as e:
                            issues, kind = [f"answer: {e}."], "exec_error"
            elif plan is None:
                kind = "output_error"
            attempts.append(ToolPlanAttempt(role, plan, issues, executed, reply.content, segment=seg))
            reuse = [e for e in executed if e.ok] or reuse
            if not issues:
                seg_executed = executed
                results = seg_results
                trace.event("toolplan_done", segment=seg + 1, attempt=n + 1)
                break
            trace.event("toolplan_rejected", segment=seg + 1, attempt=n + 1, issues=issues)
            echo = plan.to_json(answer=not cfg.respond) if plan is not None else (reply.content or "")[:4000]
            messages = list(base)
            if echo:
                messages.append({"role": "assistant", "content": echo})
            messages.append({"role": "user", "content": _repair_prompt(issues, executed, cfg.max_result_chars)})
        else:
            last = attempts[-1]
            failed = ToolPlanResult(kind, None, last.plan, results, attempts, trace, error="; ".join(last.issues))
            if cfg.reply_on_failure:
                # The plan gave up: the user still gets an honest reply (010: a refused
                # email to an invented address ended with no reply at all).
                trace.event("toolplan_gave_up", status=kind)
                _respond(model, request, failed, cfg, notes, trace, failure=failed.error)
            return failed
        assert plan is not None
        if last_seg or not (cfg.segmented and plan.more):
            break
        reuse = []
        convo = base + [{"role": "assistant", "content": plan.to_json(answer=not cfg.respond)},
                        {"role": "user", "content": _next_prompt([e for e in seg_executed if e.ok],
                                                                 cfg.max_result_chars)}]

    out = ToolPlanResult("ok", answer, plan, results, attempts, trace)
    if cfg.respond:
        _respond(model, request, out, cfg, notes, trace)
    return out
