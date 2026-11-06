"""ReAct for numeric problems: the model calls the calculator as it goes.

The counterpart of `program.solve_program` with the same inputs: a task, named
inputs, constants, a reference block and notes. Instead of writing the whole
program first, the model calls tools one round at a time and sees each value
before choosing the next step:

- `calc(expr, name?)` evaluates one expression. With `name`, the value is
  stored and later expressions can use it, the way a program's steps name
  their values.
- `answer(value)` ends the run with that number (a stop tool of
  `run_agent`), so the answer is never scraped out of text. A reply with no
  tool call ends the run too; then the last number in its text is used, and
  the result says so (`answered_by="text"`).

Thinking is off by default, like the plan.
"""

from __future__ import annotations

import keyword
import re
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Sequence

from . import calculator
from .agent import AgentResult, run_agent
from .extract import Extraction, extract_inputs
from .model import Model
from .tools import Tool, ToolRegistry
from .trace import Trace

SYSTEM = ("You solve a problem step by step with a calculator tool. You never compute "
          "numbers yourself: every number you use comes from a `calc` call or the inputs. "
          "When you have the final value, call `answer`.")


@dataclass
class ReactConfig:
    max_rounds: int = 16
    max_tokens: int = 2048
    think: Optional[bool] = False
    temperature: float = 0.2
    extract_inputs: bool = False
    extract_think: Optional[bool] = False
    extract_max_tokens: int = 2048
    extract_repairs: int = 1


@dataclass
class ReactResult:
    status: str                       # ok | no_answer | round_cap | truncated | model_error
    value: Optional[float]
    answered_by: Optional[str]        # answer_tool | text | None
    values: dict[str, float]          # named calc results
    agent: Optional[AgentResult]
    trace: Trace
    error: Optional[str] = None
    extraction: Optional[Extraction] = None

    @property
    def ok(self) -> bool:
        return self.status == "ok"

    @property
    def n_tool_calls(self) -> int:
        return len(self.agent.tool_results) if self.agent else 0

    def render(self) -> str:
        out = []
        if self.extraction is not None:
            out.append("== extract ==")
            out += [f"  {q.si_name} = {q.si_value:.10g}  ({q.note()})" for q in self.extraction.quantities]
        if self.agent is not None:
            out.append("== react ==")
            for m in self.agent.messages[2:]:
                if m["role"] == "assistant":
                    for c in m.get("tool_calls") or []:
                        out.append(f"  -> {c['function']['name']}({c['function']['arguments']})")
                    if m.get("content"):
                        out.append(f"  says: {m['content'][:500]}")
                elif m["role"] == "tool":
                    out.append(f"  <- {m['content'][:300]}")
                elif m["role"] == "user":
                    out.append(f"  user: {m['content'][:500]}")
        out.append(f"== {self.status}: value={self.value} by={self.answered_by}"
                   + (f" error={self.error}" if self.error else ""))
        return "\n".join(out)


_NUM_RE = re.compile(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")


def _last_number(text: str) -> Optional[float]:
    nums = _NUM_RE.findall(text.replace(",", "") or "")
    try:
        return float(nums[-1]) if nums else None
    except ValueError:
        return None


def react_tools(env: dict[str, float], values: dict[str, float]) -> ToolRegistry:
    """`calc` (storing named values into `env` and `values`) and `answer`."""
    reg = ToolRegistry()
    reserved = set(calculator.FUNCTIONS) | set(calculator.CONSTANTS)

    def calc(expr: str, name: str = "") -> float:
        v = calculator.evaluate(expr, env)
        if name:
            if not name.isidentifier() or keyword.iskeyword(name):
                raise calculator.CalcError(f"`{name}` is not a valid name (letters, digits, _)")
            if name in reserved or (name in env and name not in values):
                raise calculator.CalcError(f"`{name}` is already an input, constant or function; "
                                           "choose another name")
            env[name] = values[name] = v
        return v

    funcs = ", ".join(calculator.FUNCTIONS)
    reg.register(Tool(
        "calc", "Evaluate ONE arithmetic expression. Operators + - * / ** ( ). Functions: "
        f"{funcs}; pi, e. It may use the inputs, the constants, and the names of earlier "
        "named results. Give `name` to store the value for later expressions.",
        {"type": "object",
         "properties": {"expr": {"type": "string", "description": "e.g. sqrt(mu_earth / r_1)"},
                        "name": {"type": "string", "description": "optional, e.g. v_c1"}},
         "required": ["expr"]}, calc))
    reg.register(Tool(
        "answer", "Give the final numeric answer, in SI units. Ends the task.",
        {"type": "object", "properties": {"value": {"type": "number"}}, "required": ["value"]},
        lambda value: float(value)))
    return reg


def react_prompt(task: str, *, inputs: Mapping[str, float], constants: Mapping[str, float],
                 reference: str = "", notes: Sequence[str] = (),
                 input_notes: Optional[Mapping[str, str]] = None, context: str = "") -> str:
    input_notes = input_notes or {}
    inp = ("\n".join(f"    {k} = {v:.10g}" + (f"   ({input_notes[k]})" if k in input_notes else "")
                     for k, v in inputs.items())
           or "    (none: write the numbers from the problem directly into your expressions)")
    consts = ", ".join(sorted(k for k in constants if k not in calculator.CONSTANTS)) or "(none)"
    return (f"PROBLEM:\n{task.strip()}\n\n"
            + (f"{reference.strip()}\n\n" if reference.strip() else "")
            + f"Inputs:\n{inp}\nConstants: {consts}\n\n"
            + "".join(f"- {n}\n" for n in notes)
            + (f"\n{context.strip()}\n" if context.strip() else "")
            + "\nUse `calc` for every computation (name the values you will reuse), then call "
              "`answer` with the final value.")


def solve_react(model: Model, task: str, *, inputs: Optional[Mapping[str, float]] = None,
                constants: Optional[Mapping[str, float]] = None, reference: str = "",
                notes: Sequence[str] = (), config: Optional[ReactConfig] = None,
                context: str = "", input_notes: Optional[Mapping[str, str]] = None,
                trace: Optional[Trace] = None) -> ReactResult:
    """`context` is extra state for the prompt (a failed plan, when this is a
    fallback); `input_notes` shows how each input was written."""
    cfg = config or ReactConfig()
    trace = trace or Trace()
    inputs = dict(inputs or {})
    constants = dict(constants or {})
    input_notes = dict(input_notes or {})
    notes = list(notes)
    extraction: Optional[Extraction] = None
    if cfg.extract_inputs:
        extraction = extract_inputs(model, task, taken=[*constants, *inputs],
                                    max_repairs=cfg.extract_repairs, think=cfg.extract_think,
                                    max_tokens=cfg.extract_max_tokens, temperature=cfg.temperature,
                                    trace=trace)
        if extraction.error:
            return ReactResult("model_error", None, None, {}, None, trace, extraction.error, extraction)
        for k, v in extraction.inputs.items():
            inputs.setdefault(k, v)
        input_notes = {**extraction.notes, **input_notes}
        if extraction.quantities:
            notes.append("The inputs are the numbers the problem states, already converted to SI "
                         "units. Use them; do not write those numbers again.")
    env = {**constants, **inputs}
    values: dict[str, float] = {}
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": react_prompt(task, inputs=inputs, constants=constants,
                                                         reference=reference, notes=notes,
                                                         input_notes=input_notes, context=context)}]
    ag = run_agent(model, react_tools(env, values), messages, max_rounds=cfg.max_rounds,
                   max_tokens=cfg.max_tokens, think=cfg.think, temperature=cfg.temperature,
                   stop_tools=["answer"], trace=trace)
    if ag.stopped_reason == "model_error":
        return ReactResult("model_error", None, None, values, ag, trace, ag.error, extraction)
    if ag.final is not None:
        return ReactResult("ok", float(ag.final.value), "answer_tool", values, ag, trace,
                           extraction=extraction)
    v = _last_number(ag.content)
    if v is not None and ag.stopped_reason in ("answered", "round_cap"):
        return ReactResult("ok", v, "text", values, ag, trace, extraction=extraction)
    status = {"answered": "no_answer"}.get(ag.stopped_reason, ag.stopped_reason)
    return ReactResult(status, None, None, values, ag, trace,
                       error="no numeric answer in the reply", extraction=extraction)
