"""Strategies for tool-using requests: plan, ReAct, and plan with a fallback.

    plan        solve_toolplan: the whole plan of tool calls first, then run it.
    react       run_agent: one round of native tool calls at a time.
    plan_react  plan; if it still fails after its repairs, ReAct, told which
                calls already ran and what they returned (so it does not
                repeat a side effect).
    plan_think  plan; if it still fails, plan again with thinking on, reusing
                the calls that already ran.
    plan_respond  plan without an answer; the reply is written after the
                steps run, from their results (ToolPlanConfig.respond).
    adaptive    plan_respond, and the plan may stop at `"more": true` to see
                results before planning the rest (up to 4 segments).

The same split as `strategies` for numeric problems. A fallback fires on a
visible failure (invalid plan, tool error, a reference into an empty result).
A plan that runs cleanly but did the wrong thing is not caught.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from typing import Optional, Sequence

from .ambiguity import AmbiguityGate
from .agent import AgentResult, run_agent
from .model import Model
from .review import Check
from .toolplan import ToolPlanConfig, ToolPlanResult, solve_toolplan, _short
from .tools import ToolRegistry
from .trace import Trace

STRATEGIES = ("plan", "react", "plan_react", "plan_think", "plan_respond", "adaptive")

# Plan variants: ToolPlanConfig overrides, no fallback.
PLAN_VARIANTS = {"plan_respond": {"respond": True},
                 "adaptive": {"respond": True, "max_segments": 4}}

REACT_SYSTEM = ("You complete the user's request with the tools. Call tools as needed, look at "
                "each result before deciding the next step, and when the request is done, reply "
                "to the user briefly. Never invent data a tool did not return.")


@dataclass
class ToolStrategyResult:
    strategy: str
    status: str                        # ok | invalid | exec_error | output_error | round_cap | truncated | model_error
    answer: Optional[str]
    stages: list[str] = field(default_factory=list)
    plan: Optional[ToolPlanResult] = None
    agent: Optional[AgentResult] = None
    think_plan: Optional[ToolPlanResult] = None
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
        for name, r in (("plan", self.plan), ("plan_think", self.think_plan)):
            if r is not None:
                out += [f"######## stage: {name}", r.render()]
        if self.agent is not None:
            out.append("######## stage: react")
            for m in self.agent.messages[1:]:
                if m["role"] == "assistant":
                    for c in m.get("tool_calls") or []:
                        out.append(f"  -> {c['function']['name']}({json.dumps(c['function']['arguments'], default=str)})")
                    if m.get("content"):
                        out.append(f"  says: {m['content'][:800]}")
                elif m["role"] == "tool":
                    out.append(f"  <- {m['content'][:300]}")
                else:
                    out.append(f"  {m['role']}: {m['content'][:800]}")
            out.append(f"  stopped: {self.agent.stopped_reason}")
        out.append(f"== {self.status}: answer={self.answer!r}" + (f" error={self.error}" if self.error else ""))
        return "\n".join(out)


def _done_context(plan: ToolPlanResult) -> str:
    ok = [e for e in plan.executed if e.ok]
    lines = ["An earlier plan for this request failed: " + (plan.error or plan.status) + "."]
    if ok:
        lines.append("These calls already ran (their effects are done; do not repeat them):")
        lines += [f"- {e.step.tool}({json.dumps(e.step.args, default=str)}) -> {_short(e.value, 600)}"
                  for e in ok]
    return "\n".join(lines)


def solve_tools(model: Model, request: str, registry: ToolRegistry, strategy: str = "plan", *,
                plan: Optional[ToolPlanConfig] = None, max_rounds: int = 10,
                react_max_tokens: int = 2048, react_think: Optional[bool] = False,
                react_grounding: bool = True, react_empty_nudges: int = 1,
                react_review: Sequence[Check] = (), react_text_calls: bool = False,
                react_ambiguity: "bool | AmbiguityGate" = False,
                notes: Sequence[str] = (), trace: Optional[Trace] = None) -> ToolStrategyResult:
    """`react_grounding` / `react_empty_nudges`: run_agent's provenance check
    and empty-reply nudge (off for a bare "weak harness" baseline).
    `react_review`: answer checks for run_agent (harness.review).
    `react_text_calls`: run tool calls written as text (harness.textcalls).
    `react_ambiguity`: the ambiguity gate (harness.ambiguity): True for one on the
    request, or a gate built by the caller (e.g. with today's date)."""
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy {strategy!r}; one of {STRATEGIES}")
    pcfg = plan or ToolPlanConfig()
    if strategy in PLAN_VARIANTS:
        pcfg = replace(pcfg, **PLAN_VARIANTS[strategy])
    trace = trace or Trace()
    out = ToolStrategyResult(strategy, "model_error", None, trace=trace)

    def react(context: str = "") -> None:
        out.stages.append("react")
        user = request.strip() + (f"\n\n{context}" if context else "")
        if notes:
            user += "\n\n" + "\n".join(f"- {n}" for n in notes)
        ag = run_agent(model, registry, [{"role": "system", "content": REACT_SYSTEM},
                                         {"role": "user", "content": user}],
                       max_rounds=max_rounds, max_tokens=react_max_tokens, think=react_think,
                       temperature=pcfg.temperature, stop_tools=(), empty_nudges=react_empty_nudges,
                       grounding=react_grounding, review=react_review,
                       text_calls=react_text_calls,
                       ambiguity=(react_ambiguity if isinstance(react_ambiguity, AmbiguityGate)
                                  else AmbiguityGate(request) if react_ambiguity else None),
                       trace=trace)
        out.agent = ag
        out.answer = ag.content or None
        out.status = {"answered": "ok"}.get(ag.stopped_reason, ag.stopped_reason)
        out.error = ag.error

    if strategy == "react":
        react()
        return out

    out.stages.append("plan")
    # With a fallback, a failed plan hands over instead of replying to the user.
    first_cfg = replace(pcfg, reply_on_failure=False) if strategy in ("plan_react", "plan_think") else pcfg
    first = solve_toolplan(model, request, registry, config=first_cfg, notes=notes, trace=trace)
    out.plan = first
    out.status, out.answer, out.error = first.status, first.answer, first.error
    if first.ok or strategy not in ("plan_react", "plan_think") or first.status == "model_error":
        return out

    trace.event("fallback", strategy=strategy, plan_status=first.status)
    if strategy == "plan_react":
        react(_done_context(first))
    else:
        out.stages.append("plan_think")
        tp = solve_toolplan(model, request, registry,
                            config=replace(pcfg, plan_think=True, repair_think=True),
                            context=_done_context(first), notes=notes,
                            reusable=[e for e in first.executed if e.ok], trace=trace)
        out.think_plan = tp
        out.status, out.answer, out.error = tp.status, tp.answer, tp.error
    return out
