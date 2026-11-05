"""Per-run trace: every model call (tokens, latency, why it stopped, context
used vs num_ctx) and every harness event (a plan rejected, a repair asked,
a step that failed). JSON-serialisable via `to_dict()`.

Context accounting: `context_tokens` = prompt + completion tokens of one call.
At or near the model's `num_ctx`, Ollama has silently dropped the start of
the prompt, so `near_ctx_limit` flags any call within 5% of it. Caveat: with
KV-cache reuse Ollama may report only the newly evaluated prompt tokens, so
this can under-count; `prompt_chars` is kept as a cross-check.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any, Optional

from .model import Reply

CTX_MARGIN = 0.95


@dataclass
class CallRecord:
    role: str                 # plan | repair | agent | ...
    think: Optional[bool]
    prompt_tokens: int
    completion_tokens: int
    latency_s: float
    done_reason: str
    prompt_chars: int
    content_chars: int
    thinking_chars: int
    num_ctx: Optional[int]

    @property
    def context_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    @property
    def near_ctx_limit(self) -> bool:
        return bool(self.num_ctx) and self.context_tokens >= CTX_MARGIN * self.num_ctx


@dataclass
class Trace:
    calls: list[CallRecord] = field(default_factory=list)
    events: list[dict[str, Any]] = field(default_factory=list)
    started: float = field(default_factory=time.monotonic)

    def add_call(self, role: str, reply: Reply, *, messages: list[dict[str, Any]],
                 think: Optional[bool], num_ctx: Optional[int]) -> CallRecord:
        rec = CallRecord(role=role, think=think, prompt_tokens=reply.prompt_tokens,
                         completion_tokens=reply.completion_tokens, latency_s=reply.latency_s,
                         done_reason=reply.done_reason,
                         prompt_chars=sum(len(str(m.get("content", ""))) for m in messages),
                         content_chars=len(reply.content), thinking_chars=len(reply.thinking),
                         num_ctx=num_ctx)
        self.calls.append(rec)
        if rec.near_ctx_limit:
            self.event("ctx_limit", role=role, context_tokens=rec.context_tokens, num_ctx=num_ctx)
        return rec

    def event(self, kind: str, **data: Any) -> None:
        self.events.append({"kind": kind, **data})

    @property
    def prompt_tokens(self) -> int:
        return sum(c.prompt_tokens for c in self.calls)

    @property
    def completion_tokens(self) -> int:
        return sum(c.completion_tokens for c in self.calls)

    @property
    def model_latency_s(self) -> float:
        return sum(c.latency_s for c in self.calls)

    @property
    def peak_context_tokens(self) -> int:
        return max((c.context_tokens for c in self.calls), default=0)

    @property
    def elapsed_s(self) -> float:
        return time.monotonic() - self.started

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_calls": len(self.calls),
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "model_latency_s": round(self.model_latency_s, 3),
            "peak_context_tokens": self.peak_context_tokens,
            "calls": [{**asdict(c), "context_tokens": c.context_tokens,
                       "near_ctx_limit": c.near_ctx_limit} for c in self.calls],
            "events": self.events,
        }
