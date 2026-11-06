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

What it cannot do is decide from a result it has not seen yet ("if the
slot is taken, pick another"). That is ReAct's job, and the reason the
strategies in `toolstrategies` fall back to it.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Sequence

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
    max_result_chars: int = 600       # per result, in a repair prompt


def toolplan_schema(tool_names: Sequence[str]) -> dict[str, Any]:
    step = {"type": "object",
            "properties": {"name": {"type": "string"},
                           "tool": {"type": "string", "enum": list(tool_names)},
                           "args": {"type": "object"}},
            "required": ["name", "tool", "args"], "additionalProperties": False}
    return {"type": "object",
            "properties": {"steps": {"type": "array", "items": step},
                           "answer": {"type": "string"}},
            "required": ["steps", "answer"], "additionalProperties": False}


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

    def to_json(self) -> str:
        return json.dumps({"steps": [{"name": s.name, "tool": s.tool, "args": s.args} for s in self.steps],
                           "answer": self.answer})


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


@dataclass
class ToolPlanResult:
    status: str                         # ok | invalid | exec_error | output_error | model_error
    answer: Optional[str]
    plan: Optional[ToolPlan]
    results: dict[str, Any]
    attempts: list[ToolPlanAttempt]
    trace: Trace
    error: Optional[str] = None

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
            out.append(f"== attempt {n} ({a.role}) ==")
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
                out.append(f"  answer: {a.plan.answer}")
            out += [f"  ! {i}" for i in a.issues]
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
    return ToolPlan(steps, answer if isinstance(answer, str) else ""), issues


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


def validate_toolplan(plan: ToolPlan, registry: ToolRegistry, max_steps: int) -> list[str]:
    issues: list[str] = []
    if len(plan.steps) > max_steps:
        issues.append(f"the plan has {len(plan.steps)} steps; the limit is {max_steps}.")
    seen: set[str] = set()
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


def execute_toolplan(plan: ToolPlan, registry: ToolRegistry,
                     reusable: Sequence[Executed] = ()) -> tuple[list[Executed], dict[str, Any], Optional[str]]:
    """Run the steps in order. The longest prefix equal to `reusable` (steps
    that already ran and succeeded) is not re-run."""
    results: dict[str, Any] = {}
    done: list[Executed] = []
    prefix = True
    for n, s in enumerate(plan.steps, 1):
        if prefix and n <= len(reusable) and reusable[n - 1].ok and reusable[n - 1].step.key() == s.key():
            r = reusable[n - 1]
            done.append(Executed(s, True, r.value, reused=True))
            results[s.name] = r.value
            continue
        prefix = False
        try:
            args = resolve(s.args, results)
        except RefError as e:
            done.append(Executed(s, False, error=str(e), called=False))
            return done, results, f"step {n} `{s.name}`: {e}."
        r = registry.call(s.tool, args)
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


EXAMPLE = ('{"steps": [{"name": "who", "tool": "find_contact", "args": {"name": "Ana"}}, '
           '{"name": "mail", "tool": "send_email", "args": {"to": "$who.email", '
           '"subject": "Lunch", "body": "Are you free at 1?"}}], "answer": "Sent to {$who.email}."}')


def toolplan_prompt(request: str, registry: ToolRegistry, *, context: str = "",
                    notes: Sequence[str] = ()) -> str:
    rules = ["A step's args may refer to an earlier step's result: \"$name\" (the whole result), "
             "\"$name.field\", \"$name[0].field\". Inside a longer text write {$name.field}.",
             "Step names are new: letters, digits and _.",
             '"answer" is your reply to the user. It may use {$name.field} references. If the '
             'request needs no tool, use an empty steps list.',
             *notes]
    return (f"REQUEST:\n{request.strip()}\n\n"
            + (f"{context.strip()}\n\n" if context.strip() else "")
            + f"TOOLS:\n{catalogue(registry)}\n\n"
            + "RULES:\n" + "\n".join(f"- {r}" for r in rules) + "\n\n"
            + f"Example of the format (not this request):\n{EXAMPLE}\n\n"
            + "Reply with the JSON plan only.")


def _repair_prompt(issues: Sequence[str], executed: Sequence[Executed], max_chars: int) -> str:
    lines = ["Your plan has problems:"] + [f"- {i}" for i in issues]
    ok = [e for e in executed if e.ok]
    if ok:
        lines += ["", "Steps that already ran, with their results (keep them unchanged and they "
                      "will not run again):"]
        lines += [f"- {e.step.name} = {e.step.tool}({json.dumps(e.step.args, default=str)}) -> "
                  f"{_short(e.value, max_chars)}" for e in ok]
    lines += ["", "Reply with the corrected COMPLETE plan as JSON, in the same format."]
    return "\n".join(lines)


def solve_toolplan(model: Model, request: str, registry: ToolRegistry, *,
                   config: Optional[ToolPlanConfig] = None, context: str = "",
                   notes: Sequence[str] = (), reusable: Sequence[Executed] = (),
                   system: str = SYSTEM, trace: Optional[Trace] = None) -> ToolPlanResult:
    """`reusable`: successful calls from an earlier run, not repeated when the
    new plan starts with them."""
    cfg = config or ToolPlanConfig()
    trace = trace or Trace()
    base = [{"role": "system", "content": system},
            {"role": "user", "content": toolplan_prompt(request, registry, context=context, notes=notes)}]
    messages = list(base)
    attempts: list[ToolPlanAttempt] = []
    reuse = list(reusable)
    schema = toolplan_schema(registry.names) if cfg.structured else None
    for n in range(cfg.max_repairs + 1):
        role = "plan" if n == 0 else "repair"
        think = cfg.plan_think if n == 0 else cfg.repair_think
        try:
            reply: Reply = model.chat(messages, format=schema, think=think, temperature=cfg.temperature,
                                      max_tokens=cfg.plan_max_tokens if n == 0 else cfg.repair_max_tokens)
        except Exception as e:
            trace.event("model_error", role=role, error=repr(e))
            last = attempts[-1].plan if attempts else None
            return ToolPlanResult("model_error", None, last, {}, attempts, trace, error=repr(e))
        trace.add_call(f"tool{role}", reply, messages=messages, think=think,
                       num_ctx=getattr(model, "num_ctx", None))
        plan, issues = parse_toolplan(reply.content, reply.truncated)
        executed: list[Executed] = []
        results: dict[str, Any] = {}
        answer: Optional[str] = None
        kind = "invalid"
        if plan is not None and not issues:
            issues = validate_toolplan(plan, registry, cfg.max_steps)
            if not issues:
                executed, results, err = execute_toolplan(plan, registry, reuse)
                if err:
                    issues, kind = [err], "exec_error"
                else:
                    try:
                        answer = resolve(plan.answer, results)
                    except RefError as e:
                        issues, kind = [f"answer: {e}."], "exec_error"
        elif plan is None:
            kind = "output_error"
        attempts.append(ToolPlanAttempt(role, plan, issues, executed, reply.content))
        reuse = [e for e in executed if e.ok] or reuse
        if not issues:
            trace.event("toolplan_done", attempt=n + 1)
            return ToolPlanResult("ok", answer, plan, results, attempts, trace)
        trace.event("toolplan_rejected", attempt=n + 1, issues=issues)
        echo = plan.to_json() if plan is not None else (reply.content or "")[:4000]
        messages = list(base)
        if echo:
            messages.append({"role": "assistant", "content": echo})
        messages.append({"role": "user", "content": _repair_prompt(issues, executed, cfg.max_result_chars)})
    last = attempts[-1]
    return ToolPlanResult(kind, None, last.plan, {}, attempts, trace, error="; ".join(last.issues))
