"""A native tool-calling loop: the open-ended counterpart of `program`.

`solve_program` fits problems a plan can lay out up front. An assistant also
needs a loop that calls tools as it goes (read a file, then decide). This is
that loop, with the eval lessons built in:

- tool calls are structured (`Reply.tool_calls`), never parsed out of text;
- the round cap counts model round-trips, not individual calls, and every
  call made on the capping round still gets its result;
- reasoning (`Reply.thinking`) is never fed back as history;
- at the cap, one last call without tools forces an answer;
- a `stop_tools` call (an `answer` / `finish` tool) ends the loop with its
  result as the answer, so a structured answer never has to be scraped out
  of text.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Optional

from .model import Model
from .tools import ToolRegistry, ToolResult
from .trace import Trace

FINAL_NUDGE = "Tool budget used up. Answer now with what you have."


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
              trace: Optional[Trace] = None) -> AgentResult:
    trace = trace or Trace()
    stop = set(stop_tools)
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
        turn: dict[str, Any] = {"role": "assistant", "content": reply.content}
        if reply.tool_calls:
            turn["tool_calls"] = [{"function": {"name": c.name, "arguments": c.arguments}}
                                  for c in reply.tool_calls]
        msgs.append(turn)
        if not reply.tool_calls:
            return AgentResult(reply.content, "truncated" if reply.truncated else "answered",
                               msgs, results, trace)
        for c in reply.tool_calls:
            r = registry.call(c.name, c.arguments)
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
