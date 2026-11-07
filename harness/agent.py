"""A native tool-calling loop: the open-ended counterpart of `program`.

`solve_program` fits problems a plan can lay out up front. An assistant also
needs a loop that calls tools as it goes (read a file, then decide). This is
that loop, with the eval lessons built in:

- tool calls are structured (`Reply.tool_calls`). With `text_calls`, a reply
  with no structured call whose text holds one (`{"name": T, "parameters":
  ...}` naming a registered tool, harness.textcalls) is run as that call:
  small models whose server template misses the call would otherwise end
  the loop with the JSON as their answer;
- the round cap counts model round-trips, not individual calls, and every
  call made on the capping round still gets its result;
- reasoning (`Reply.thinking`) is never fed back as history;
- at the cap, one last call without tools forces an answer;
- a `stop_tools` call (an `answer` / `finish` tool) ends the loop with its
  result as the answer, so a structured answer never has to be scraped out
  of text;
- an empty reply (no text, no tool call) is not an answer: the model is
  nudged once to continue;
- a tool's `grounded` arguments must hold values the model was given (the
  messages or an earlier result), so an invented email address is refused;
- with an ambiguity gate (harness.ambiguity), a write whose target is one of
  several matches the request does not tell apart is refused, with the
  matches listed, so the model asks instead of picking;
- `review` checks (harness.review) look at a final answer before it is
  accepted: answered without looking anything up, or announced an action it
  never took. Each fires at most once, as a nudge.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Iterable, Optional, Sequence

from .ambiguity import AmbiguityGate
from .grounding import Grounding
from .model import Model
from .review import Check, ReviewState, first_nudge
from .textcalls import parse_text_calls
from .tools import ToolRegistry, ToolResult
from .trace import Trace

FINAL_NUDGE = "Tool budget used up. Answer now with what you have."
EMPTY_NUDGE = ("Your last message was empty. Continue the request: call the next tool it needs, "
               "or, if it is done, reply to the user.")


@dataclass
class AgentResult:
    content: str
    stopped_reason: str            # answered | round_cap | truncated | model_error
    messages: list[dict[str, Any]]
    tool_results: list[ToolResult] = field(default_factory=list)
    trace: Trace = field(default_factory=Trace)
    error: Optional[str] = None
    final: Optional[ToolResult] = None     # the successful stop-tool call, if one ended the loop

    @property
    def n_rounds(self) -> int:
        return sum(1 for c in self.trace.calls if c.role == "agent")


def run_agent(model: Model, registry: ToolRegistry, messages: list[dict[str, Any]], *,
              max_rounds: int = 8, max_tokens: int = 2048, think: Optional[bool] = False,
              temperature: float = 0.2, stop_tools: Iterable[str] = (),
              empty_nudges: int = 1, grounding: bool = True,
              review: Sequence[Check] = (), text_calls: bool = False,
              ambiguity: Optional[AmbiguityGate] = None, gates: Sequence[Any] = (),
              trace: Optional[Trace] = None) -> AgentResult:
    """`empty_nudges`: how many times an empty reply (no text, no tool call)
    is answered with a nudge to continue instead of ending the loop.
    `grounding`: check tools' `grounded` args against the messages and the
    tool results so far (harness.grounding).
    `review`: checks on a final answer (harness.review); one that fires sends
    its nudge back and the loop goes on (each at most once).
    `text_calls`: run a tool call written in the reply's text (harness.textcalls).
    `ambiguity`: refuse writes that pick one of several matches (harness.ambiguity).
    `gates`: more gates of the same shape (`check(tool, args) -> error or None`,
    `observe(tool, args, ok, value)`), e.g. harness.confirm.ConfirmGate."""
    trace = trace or Trace()
    stop = set(stop_tools)
    nudges = 0
    fired: set[str] = set()
    ground = (Grounding.from_texts(str(m.get("content") or "") for m in messages if m.get("role") != "assistant")
              if grounding else None)
    msgs = [dict(m) for m in messages]
    results: list[ToolResult] = []
    num_ctx = getattr(model, "num_ctx", None)
    for _ in range(max_rounds):
        try:
            reply = model.chat(msgs, tools=registry.specs(), think=think,
                               max_tokens=max_tokens, temperature=temperature)
        except Exception as e:
            trace.event("model_error", error=repr(e))
            return AgentResult("", "model_error", msgs, results, trace, error=repr(e))
        trace.add_call("agent", reply, messages=msgs, think=think, num_ctx=num_ctx)
        if text_calls and not reply.tool_calls and reply.content:
            calls, rest = parse_text_calls(reply.content, registry.names)
            if calls:
                trace.event("text_tool_calls", names=[c.name for c in calls])
                reply = replace(reply, tool_calls=calls, content=rest)
        turn: dict[str, Any] = {"role": "assistant", "content": reply.content}
        if reply.tool_calls:
            turn["tool_calls"] = [{"function": {"name": c.name, "arguments": c.arguments}}
                                  for c in reply.tool_calls]
        msgs.append(turn)
        if not reply.tool_calls:
            if not (reply.content or "").strip() and not reply.truncated and nudges < empty_nudges:
                # An empty message is not an answer (010: ReAct stopped mid-task,
                # after the lookups and before the email, in 3 of 3 runs).
                nudges += 1
                trace.event("empty_reply_nudge")
                msgs.append({"role": "user", "content": EMPTY_NUDGE})
                continue
            if review and (reply.content or "").strip() and not reply.truncated:
                hit = first_nudge(review, ReviewState(reply.content, results), fired)
                if hit:
                    fired.add(hit[0])
                    trace.event("review_nudge", check=hit[0])
                    msgs.append({"role": "user", "content": hit[1]})
                    continue
            return AgentResult(reply.content, "truncated" if reply.truncated else "answered",
                               msgs, results, trace)
        for c in reply.tool_calls:
            tool = registry.tools.get(c.name)
            active = [g for g in ([ambiguity] if ambiguity is not None else []) + list(gates)
                      if tool is not None and isinstance(c.arguments, dict)]
            err, kind = None, None
            for g in active:
                err = g.check(tool, c.arguments)
                if err:
                    kind = "ambiguity_block" if g is ambiguity else "gate_block"
                    break
            if err:
                trace.event(kind, name=c.name, gate=type(g).__name__)
                r = ToolResult(c.name, False, error=err)
            else:
                r = registry.call(c.name, c.arguments, grounding=ground)
            for g in active:
                g.observe(tool, c.arguments, r.ok, r.value)
            results.append(r)
            trace.event("tool", name=c.name, ok=r.ok, error=r.error)
            msgs.append(r.to_message())
            if r.ok and c.name in stop:
                return AgentResult(reply.content, "answered", msgs, results, trace, final=r)

    msgs.append({"role": "user", "content": FINAL_NUDGE})
    try:
        reply = model.chat(msgs, think=think, max_tokens=max_tokens, temperature=temperature)
    except Exception as e:
        trace.event("model_error", error=repr(e))
        return AgentResult("", "model_error", msgs, results, trace, error=repr(e))
    trace.add_call("final", reply, messages=msgs, think=think, num_ctx=num_ctx)
    msgs.append({"role": "assistant", "content": reply.content})
    return AgentResult(reply.content, "round_cap", msgs, results, trace)
