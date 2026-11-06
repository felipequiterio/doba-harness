"""Strategies for numeric problems: plan, ReAct, and plan with a fallback.

    plan        solve_program: write the whole program, validate, run, repair.
    react       solve_react: calculator calls one round at a time.
    plan_react  plan; if it still fails after its repairs, ReAct, told what
                the plan computed and what went wrong.
    plan_think  plan; if it still fails, plan again with thinking on.

Eval 009 measured plan with thinking off at 87% (oracle cards) and with
thinking on at 99%, at ~25x the time. A fallback spends that only where the
cheap path failed. A fallback fires on a *visible* failure (invalid plan,
math error, no answer): a valid plan with the wrong formula runs to the end
and is not caught. That is the limit this comparison measures.

Inputs are extracted once, before the first stage, and passed to both stages.
Every stage writes to one shared `Trace`, so tokens and latency are the
whole run's.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Mapping, Optional, Sequence

from .extract import Extraction, extract_inputs
from .model import Model
from .program import ProgramConfig, ProgramResult, solve_program
from .react import ReactConfig, ReactResult, solve_react
from .trace import Trace

STRATEGIES = ("plan", "react", "plan_react", "plan_think")


@dataclass
class StrategyResult:
    strategy: str
    status: str
    value: Optional[float]
    stages: list[str] = field(default_factory=list)       # the stages that ran, in order
    plan: Optional[ProgramResult] = None
    react: Optional[ReactResult] = None
    think_plan: Optional[ProgramResult] = None
    extraction: Optional[Extraction] = None
    trace: Trace = field(default_factory=Trace)
    error: Optional[str] = None

    @property
    def ok(self) -> bool:
        return self.status == "ok"

    @property
    def fallback_used(self) -> bool:
        return len(self.stages) > 1

    def render(self) -> str:
        out = [f"strategy={self.strategy} stages={self.stages}"]
        if self.extraction is not None:
            out.append("== extract ==")
            out += [f"  {q.si_name} = {q.si_value:.10g}  ({q.note()})" for q in self.extraction.quantities]
            out += [f"  dropped: {d}" for d in self.extraction.dropped]
        for name, r in (("plan", self.plan), ("react", self.react), ("plan_think", self.think_plan)):
            if r is not None:
                out.append(f"######## stage: {name}")
                out.append(r.render())
        out.append(f"== {self.status}: value={self.value}" + (f" error={self.error}" if self.error else ""))
        return "\n".join(out)


def _failed_plan_context(res: ProgramResult) -> str:
    lines = ["An earlier attempt wrote a program for this problem and it failed."]
    if res.program is not None:
        lines.append("Its program: " + res.program.to_json())
    if res.error:
        lines.append(f"Problems: {res.error}")
    if res.values:
        lines.append("Values it computed: " + ", ".join(f"{k} = {v:.6g}" for k, v in res.values.items()))
    lines.append("Solve the problem with the tools; reuse what is right, fix what is wrong.")
    return "\n".join(lines)


def solve_numeric(model: Model, task: str, strategy: str = "plan", *,
                  inputs: Optional[Mapping[str, float]] = None,
                  constants: Optional[Mapping[str, float]] = None, reference: str = "",
                  notes: Sequence[str] = (), program: Optional[ProgramConfig] = None,
                  react: Optional[ReactConfig] = None, extract: bool = False,
                  trace: Optional[Trace] = None) -> StrategyResult:
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy {strategy!r}; one of {STRATEGIES}")
    pcfg = replace(program or ProgramConfig(), extract_inputs=False)
    rcfg = replace(react or ReactConfig(temperature=pcfg.temperature), extract_inputs=False)
    trace = trace or Trace()
    inputs = dict(inputs or {})
    constants = dict(constants or {})
    notes = list(notes)
    input_notes: dict[str, str] = {}
    out = StrategyResult(strategy, "model_error", None, trace=trace)

    if extract:
        ex = extract_inputs(model, task, taken=[*constants, *inputs],
                            max_repairs=pcfg.extract_repairs, think=pcfg.extract_think,
                            max_tokens=pcfg.extract_max_tokens, temperature=pcfg.temperature,
                            structured=pcfg.structured, trace=trace)
        out.extraction = ex
        if ex.error:
            out.error = ex.error
            return out
        for k, v in ex.inputs.items():
            inputs.setdefault(k, v)
        input_notes = ex.notes
        if ex.quantities:
            notes.append("The inputs are the numbers the problem states, already converted to "
                         "SI units. Use them; do not write those numbers again.")

    common = dict(inputs=inputs, constants=constants, reference=reference, notes=notes,
                  input_notes=input_notes, trace=trace)

    if strategy == "react":
        out.stages.append("react")
        out.react = solve_react(model, task, config=rcfg, **common)
        out.status, out.value, out.error = out.react.status, out.react.value, out.react.error
        return out

    out.stages.append("plan")
    out.plan = solve_program(model, task, config=pcfg, **common)
    out.status, out.value, out.error = out.plan.status, out.plan.value, out.plan.error
    if out.plan.ok or strategy == "plan" or out.plan.status == "model_error":
        return out

    trace.event("fallback", strategy=strategy, plan_status=out.plan.status)
    if strategy == "plan_react":
        out.stages.append("react")
        out.react = solve_react(model, task, config=rcfg, context=_failed_plan_context(out.plan), **common)
        out.status, out.value, out.error = out.react.status, out.react.value, out.react.error
    else:  # plan_think
        out.stages.append("plan_think")
        out.think_plan = solve_program(model, task, config=replace(pcfg, plan_think=True,
                                                                   repair_think=True), **common)
        out.status, out.value, out.error = (out.think_plan.status, out.think_plan.value,
                                            out.think_plan.error)
    return out


__all__ = ["STRATEGIES", "StrategyResult", "solve_numeric"]
