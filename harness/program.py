"""Plan → validate → execute → repair → answer, for problems a short program
of named calculator expressions can solve.

The evals (008, 009) showed the 4B plans well and executes badly: when it
writes a program and the harness runs it, accuracy rose from 68% to 100% on
008's problems at ~0.4x the tokens. The remaining failures were plans that
used a name nothing defined (`v_t1`) or an invented constant (`mu_eff`).
Both are visible before anything runs, so this module:

1. PLAN — one model call. With `format` = `program_schema()`, the reply is
   JSON of the form {"steps": [{"name", "expr"}, ...], "answer": "<step>"}
   by construction (constrained decoding), not text to scrape.
2. VALIDATE — statically: every step parses, every name it reads is an
   input, a constant or an EARLIER step, every function is known, names are
   new, the step count is within budget (a long plan is sent back, never cut
   and scored), and `answer` names a step.
3. EXECUTE — deterministically, only the steps `answer` depends on.
4. REPAIR — on any problem, the model gets the task, its own program, and
   the problems (plus values computed so far), and returns a corrected
   program. Bounded by `max_repairs`. The repair prompt is that compact
   state, not the replayed chat or the reasoning.
"""

from __future__ import annotations

import difflib
import json
import keyword
import re
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Sequence

from . import calculator
from .extract import Extraction, extract_inputs
from .model import Model, Reply
from .trace import Trace


@dataclass
class ProgramConfig:
    max_steps: int = 32
    max_repairs: int = 2
    plan_think: Optional[bool] = False    # thinking costs minutes per call at ~65 tok/s
    repair_think: Optional[bool] = False
    plan_max_tokens: int = 8192
    repair_max_tokens: int = 4096
    temperature: float = 0.2
    structured: bool = True               # send program_schema() as `format`
    max_echo_chars: int = 6000            # cap on the previous reply echoed in a repair
    # Input extraction (harness.extract): one call before the plan that copies
    # the problem's numbers with their units; the harness converts to SI.
    extract_inputs: bool = False
    extract_think: Optional[bool] = False
    extract_max_tokens: int = 2048
    extract_repairs: int = 1


SYSTEM = ("You solve a problem by writing a short PROGRAM: an ordered list of named steps, "
          "each computing ONE quantity with a calculator expression. The system runs the "
          "program for you. You never compute numbers yourself.")

EXAMPLE = ('{"steps": [{"name": "area", "expr": "pi * radius**2"}, '
           '{"name": "volume", "expr": "area * height"}], "answer": "volume"}')


def program_schema() -> dict[str, Any]:
    """JSON schema for a program; passed to the model as `format`.

    There is deliberately no `maxItems`: a grammar cap would force the model to
    close the list early and the last step would not be the answer. Length is
    checked by `validate`, which sends a long plan back for repair."""
    step = {"type": "object",
            "properties": {"name": {"type": "string"}, "expr": {"type": "string"}},
            "required": ["name", "expr"], "additionalProperties": False}
    return {"type": "object",
            "properties": {"steps": {"type": "array", "items": step, "minItems": 1},
                           "answer": {"type": "string"}},
            "required": ["steps", "answer"], "additionalProperties": False}


# ---------------------------------------------------------------------------
# Program and issues
# ---------------------------------------------------------------------------
@dataclass
class Step:
    name: str
    expr: str


@dataclass
class Program:
    steps: list[Step]
    answer: str
    answer_implicit: bool = False     # no `answer` field: the last step was used

    def to_json(self) -> str:
        return json.dumps({"steps": [{"name": s.name, "expr": s.expr} for s in self.steps],
                           "answer": self.answer})


@dataclass
class Issue:
    kind: str                 # output | budget | step | name | function | syntax | answer | exec
    message: str
    step: Optional[int] = None    # 1-based

    def render(self, program: Optional[Program]) -> str:
        if self.step is not None and program is not None and 0 < self.step <= len(program.steps):
            s = program.steps[self.step - 1]
            return f"step {self.step} `{s.name} = {s.expr}`: {self.message}"
        return self.message


def parse_program(text: str, *, truncated: bool = False) -> tuple[Optional[Program], list[Issue]]:
    """Read a program out of a reply. With structured output this is plain
    `json.loads`; the lenient fallbacks serve unconstrained models."""
    if truncated:
        return None, [Issue("output", "your output was cut off at the token limit before the "
                                      "program was complete. Write a shorter program, with no "
                                      "explanation.")]
    t = (text or "").strip()
    if not t:
        return None, [Issue("output", "your reply was empty. Reply with the program as JSON.")]
    data: Any = None
    try:
        data = json.loads(t)
    except json.JSONDecodeError:
        t = re.sub(r"<think>.*?(</think>|\Z)", "", t, flags=re.DOTALL)
        fence = re.search(r"```(?:json)?\s*(.*?)```", t, flags=re.DOTALL)
        if fence:
            t = fence.group(1)
        pairs = [("{", "}"), ("[", "]")]
        # Try the outermost container first: `[{...}]` is a list, not its first object.
        pairs.sort(key=lambda p: t.find(p[0]) if p[0] in t else len(t))
        for open_, close in pairs:
            i, j = t.find(open_), t.rfind(close)
            if 0 <= i < j:
                try:
                    data = json.loads(t[i:j + 1])
                    break
                except json.JSONDecodeError:
                    pass
    if data is None:
        return None, [Issue("output", "your reply was not valid JSON. Reply with the program "
                                      "as JSON only.")]
    if isinstance(data, list):
        data = {"steps": data}
    if not isinstance(data, dict) or not isinstance(data.get("steps"), list):
        return None, [Issue("output", 'the JSON must be an object with a "steps" list and an '
                                      '"answer".')]
    steps, issues = [], []
    for i, item in enumerate(data["steps"], 1):
        if not isinstance(item, dict) or not item.get("name") or item.get("expr") in (None, ""):
            issues.append(Issue("step", f'step {i} must be an object with a "name" and an "expr".'))
            continue
        steps.append(Step(str(item["name"]).strip(), str(item["expr"]).strip()))
    if issues:
        return None, issues
    answer = data.get("answer")
    implicit = not (isinstance(answer, str) and answer.strip())
    if implicit:
        answer = steps[-1].name if steps else ""
    return Program(steps, str(answer).strip(), implicit), []


def _hint(name: str, candidates: Sequence[str]) -> str:
    close = difflib.get_close_matches(name, list(candidates), n=2, cutoff=0.6)
    return f" Did you mean {' or '.join(f'`{c}`' for c in close)}?" if close else ""


def validate(program: Program, known: Mapping[str, float], *, max_steps: int) -> list[Issue]:
    """Static checks; returns every problem found (empty = runnable)."""
    issues: list[Issue] = []
    n = len(program.steps)
    if n == 0:
        return [Issue("budget", "the program has no steps.")]
    if n > max_steps:
        issues.append(Issue("budget", f"the program has {n} steps; the limit is {max_steps}. "
                                      "Combine steps so it fits."))
    later = {s.name: i for i, s in enumerate(program.steps, 1)}
    defined: list[str] = []
    seen: set[str] = set()
    for i, s in enumerate(program.steps, 1):
        if not s.name.isidentifier() or keyword.iskeyword(s.name):
            issues.append(Issue("name", f"`{s.name}` is not a valid name; use letters, digits "
                                        "and _ only, starting with a letter.", i))
        elif s.name in known or s.name in calculator.CONSTANTS:
            issues.append(Issue("name", f"`{s.name}` is already an input or constant; give "
                                        "this step a new name.", i))
        elif s.name in calculator.FUNCTIONS:
            issues.append(Issue("name", f"`{s.name}` is a function name; give this step a "
                                        "new name.", i))
        elif s.name in seen:
            issues.append(Issue("name", f"`{s.name}` is already defined by an earlier step; "
                                        "every step needs a new name.", i))
        try:
            p = calculator.parse(s.expr)
        except calculator.CalcError as e:
            issues.append(Issue("syntax", f"{e}.", i))
        else:
            for f in sorted(p.calls):
                if f not in calculator.FUNCTIONS:
                    issues.append(Issue("function", f"unknown function `{f}`. Available: "
                                        f"{', '.join(calculator.FUNCTIONS)}." + _hint(f, list(calculator.FUNCTIONS)), i))
            for name in sorted(p.names):
                if name in known or name in calculator.CONSTANTS or name in seen:
                    continue
                if name == s.name:
                    issues.append(Issue("name", f"the step uses its own name `{name}`.", i))
                elif name in later:
                    issues.append(Issue("name", f"`{name}` is only defined later (step "
                                                f"{later[name]}); steps run in order, so "
                                                "move it earlier.", i))
                else:
                    pool = list(known) + defined
                    issues.append(Issue("name", f"unknown name `{name}`. It is not an input, "
                                        "a constant or an earlier step." + _hint(name, pool)
                                        + " If it is a quantity you need, add an earlier step "
                                        "that computes it; if it is a constant, write its "
                                        "numeric value.", i))
        seen.add(s.name)
        defined.append(s.name)
    if program.answer not in seen:
        issues.append(Issue("answer", f'"answer" is `{program.answer}`, which is not a step '
                                      "name. Set it to the step whose value answers the "
                                      "problem." + _hint(program.answer, defined)))
    return issues


def needed_steps(program: Program) -> list[int]:
    """0-based indices of the steps `answer` depends on, in program order.
    Assumes `validate` passed."""
    idx = {s.name: i for i, s in enumerate(program.steps)}
    need: set[int] = set()
    stack = [idx[program.answer]]
    while stack:
        i = stack.pop()
        if i in need:
            continue
        need.add(i)
        for name in calculator.parse(program.steps[i].expr).names:
            if name in idx:
                stack.append(idx[name])
    return sorted(need)


def execute(program: Program, known: Mapping[str, float]) -> tuple[dict[str, float], Optional[Issue]]:
    """Run the needed steps in order. Returns (values, issue-or-None)."""
    env = dict(known)
    values: dict[str, float] = {}
    for i in needed_steps(program):
        s = program.steps[i]
        try:
            v = calculator.evaluate(s.expr, env)
        except calculator.CalcError as e:
            used = sorted(calculator.parse(s.expr).names)
            where = ", ".join(f"{n} = {env[n]:.6g}" for n in used if n in env)
            return values, Issue("exec", f"{e}" + (f" (where {where})" if where else "") + ".", i + 1)
        env[s.name] = values[s.name] = v
    return values, None


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------
def plan_prompt(task: str, *, inputs: Mapping[str, float], constants: Mapping[str, float],
                reference: str = "", notes: Sequence[str] = (),
                input_notes: Optional[Mapping[str, str]] = None) -> str:
    input_notes = input_notes or {}
    if inputs:
        inp = "\n".join(f"    {k} = {v:.10g}" + (f"   ({input_notes[k]})" if k in input_notes else "")
                        for k, v in inputs.items())
    else:
        inp = ("    (none: write the numbers from the problem directly into your "
               "expressions)")
    consts = ", ".join(sorted(k for k in constants if k not in calculator.CONSTANTS)) or "(none)"
    rules = ["An expression may use only the inputs, the constants, the functions, "
             "and the names of EARLIER steps.",
             "Every step name is new: letters, digits and _, not an input, constant "
             "or function name.",
             '"answer" is the name of the step whose value answers the problem.',
             *notes]
    return (f"PROBLEM:\n{task.strip()}\n\n"
            + (f"{reference.strip()}\n\n" if reference.strip() else "")
            + "AVAILABLE in expressions:\n"
            f"  Inputs:\n{inp}\n"
            f"  Constants: {consts}\n"
            f"  Functions: {', '.join(calculator.FUNCTIONS)}; and pi, e.\n\n"
            "RULES:\n" + "\n".join(f"- {r}" for r in rules) + "\n\n"
            f"Example of the format (not this problem's answer):\n{EXAMPLE}\n\n"
            "Reply with the JSON program only.")


def repair_prompt(issues: Sequence[Issue], program: Optional[Program],
                  values: Mapping[str, float]) -> str:
    lines = ["Your program has problems:"] + [f"- {i.render(program)}" for i in issues]
    if values:
        lines += ["", "Values computed so far: "
                  + ", ".join(f"{k} = {v:.6g}" for k, v in values.items())]
    lines += ["", "Reply with the corrected COMPLETE program as JSON, in the same format. "
                  "Change only what is needed."]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# The loop
# ---------------------------------------------------------------------------
@dataclass
class Attempt:
    role: str                       # plan | repair
    program: Optional[Program]
    issues: list[Issue]
    values: dict[str, float] = field(default_factory=dict)
    reply: str = ""
    thinking: str = ""


@dataclass
class ProgramResult:
    status: str                     # ok | invalid | exec_error | output_error | model_error
    value: Optional[float]
    answer: Optional[str]
    program: Optional[Program]
    values: dict[str, float]
    attempts: list[Attempt]
    trace: Trace
    error: Optional[str] = None
    extraction: Optional[Extraction] = None

    @property
    def ok(self) -> bool:
        return self.status == "ok"

    @property
    def n_repairs(self) -> int:
        return max(0, sum(1 for a in self.attempts if a.role == "repair"))

    def render(self) -> str:
        """Human-readable log of every attempt."""
        out = []
        if self.extraction is not None:
            ex = self.extraction
            for n, a in enumerate(ex.attempts, 1):
                out.append(f"== extract {n} ==")
                out += [f"  {q.si_name} = {q.si_value:.10g}  ({q.note()})" for q in a.accepted]
                out += [f"  ! {i}" for i in a.issues]
            if ex.dropped:
                out.append("  dropped: " + "; ".join(ex.dropped))
        for n, a in enumerate(self.attempts, 1):
            out.append(f"== attempt {n} ({a.role}) ==")
            if a.thinking:
                out.append(f"<think>\n{a.thinking}\n</think>")
            if a.program is None:
                out.append(f"reply: {a.reply[:2000]}")
            else:
                for i, s in enumerate(a.program.steps, 1):
                    v = a.values.get(s.name)
                    out.append(f"  [{i}] {s.name} = {s.expr}" + (f"  =>  {v:.10g}" if v is not None else ""))
                out.append(f"  answer: {a.program.answer}" + (" (implicit)" if a.program.answer_implicit else ""))
            out += [f"  ! {i.render(a.program)}" for i in a.issues]
        out.append(f"== {self.status}: value={self.value} answer={self.answer}"
                   + (f" error={self.error}" if self.error else ""))
        return "\n".join(out)


def solve_program(model: Model, task: str, *, inputs: Optional[Mapping[str, float]] = None,
                  constants: Optional[Mapping[str, float]] = None, reference: str = "",
                  notes: Sequence[str] = (), config: Optional[ProgramConfig] = None,
                  input_notes: Optional[Mapping[str, str]] = None,
                  trace: Optional[Trace] = None) -> ProgramResult:
    """`input_notes` shows how an input was written (`400 km`) next to it."""
    cfg = config or ProgramConfig()
    trace = trace or Trace()
    inputs = dict(inputs or {})
    constants = dict(constants or {})
    extraction: Optional[Extraction] = None
    if cfg.extract_inputs:
        extraction = extract_inputs(model, task, taken=[*constants, *inputs],
                                    max_repairs=cfg.extract_repairs, think=cfg.extract_think,
                                    max_tokens=cfg.extract_max_tokens, temperature=cfg.temperature,
                                    structured=cfg.structured, trace=trace)
        if extraction.error:
            return ProgramResult("model_error", None, None, None, {}, [], trace,
                                 error=extraction.error, extraction=extraction)
        for k, v in extraction.inputs.items():
            inputs.setdefault(k, v)
        if extraction.quantities:
            notes = [*notes, "The inputs are the numbers the problem states, already converted "
                             "to SI units. Use them; do not write those numbers again."]
    result = _plan_loop(model, task, inputs, constants, reference, notes, cfg, trace,
                        {**(extraction.notes if extraction else {}), **(input_notes or {})})
    result.extraction = extraction
    return result


def _plan_loop(model: Model, task: str, inputs: dict[str, float], constants: dict[str, float],
               reference: str, notes: Sequence[str], cfg: ProgramConfig, trace: Trace,
               input_notes: Mapping[str, str]) -> ProgramResult:
    known = {**constants, **inputs}
    base = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": plan_prompt(task, inputs=inputs, constants=constants,
                                                    reference=reference, notes=notes,
                                                    input_notes=input_notes)}]
    messages = list(base)
    attempts: list[Attempt] = []
    schema = program_schema() if cfg.structured else None

    for n in range(cfg.max_repairs + 1):
        role = "plan" if n == 0 else "repair"
        think = cfg.plan_think if n == 0 else cfg.repair_think
        try:
            reply: Reply = model.chat(messages, format=schema, think=think,
                                      max_tokens=cfg.plan_max_tokens if n == 0 else cfg.repair_max_tokens,
                                      temperature=cfg.temperature)
        except Exception as e:
            trace.event("model_error", role=role, error=repr(e))
            last = attempts[-1].program if attempts else None
            return ProgramResult("model_error", None, None, last, {}, attempts, trace, error=repr(e))
        trace.add_call(role, reply, messages=messages, think=think, num_ctx=getattr(model, "num_ctx", None))

        program, issues = parse_program(reply.content, truncated=reply.truncated)
        values: dict[str, float] = {}
        if program is not None:
            issues = validate(program, known, max_steps=cfg.max_steps)
            if not issues:
                values, exec_issue = execute(program, known)
                if exec_issue:
                    issues = [exec_issue]
        attempts.append(Attempt(role, program, issues, values, reply.content, reply.thinking))
        if not issues:
            assert program is not None
            trace.event("solved", attempt=n + 1)
            return ProgramResult("ok", values[program.answer], program.answer, program, values,
                                 attempts, trace)
        trace.event("rejected", attempt=n + 1, issues=[i.render(program) for i in issues])

        # Compact repair state: the task, the model's last program (never its
        # reasoning), and what is wrong with it.
        echo = program.to_json() if program is not None else reply.content[:cfg.max_echo_chars]
        messages = list(base)
        if echo:
            messages.append({"role": "assistant", "content": echo})
        messages.append({"role": "user", "content": repair_prompt(issues, program, values)})

    last = attempts[-1]
    kinds = {i.kind for i in last.issues}
    status = ("exec_error" if kinds == {"exec"} else
              "output_error" if last.program is None else "invalid")
    return ProgramResult(status, None, None, last.program, last.values, attempts, trace,
                         error="; ".join(i.render(last.program) for i in last.issues))
