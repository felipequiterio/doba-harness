"""Answer review: cheap checks on a final answer before the loop accepts it.

Eval 010, v4: the failures left after the calendar and the date tool were
not arithmetic. They were answers the loop could have caught:
- the 4B answered without looking anything up ("09:00 + 50min" for "do
  dentista eu vou direto pro aeroporto", never listing today's events), and
  Gemini asked the user for what a tool would have told it;
- the 4B said "Vou enviar o email perguntando…" and stopped, with no call
  (asst-v4-09, 0/3).

A check looks at the run so far and returns a nudge for the model, or None.
`run_agent(review=...)` runs the checks when the model gives a final answer;
the first one that fires is sent back as a user message and the loop goes
on. Each check fires at most once per run, so a model that keeps its answer
after a nudge is not asked again.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable, Iterable, Optional

from .tools import ToolResult


@dataclass
class ReviewState:
    """What a check sees: the final answer and every tool result so far."""
    answer: str
    results: list[ToolResult] = field(default_factory=list)

    def called(self, names: Iterable[str], ok_only: bool = True) -> bool:
        names = set(names)
        return any(r.name in names and (r.ok or not ok_only) for r in self.results)


@dataclass(frozen=True)
class Check:
    name: str
    fn: Callable[[ReviewState], Optional[str]]

    def __call__(self, state: ReviewState) -> Optional[str]:
        return self.fn(state)


LOOK_NUDGE = ("Before you answer: you have not looked anything up. If the answer depends on the "
              "user's calendar, tasks, notes, files or contacts, look it up with a tool now instead "
              "of guessing or asking the user. If it does not, give your answer again.")


def looked_up(lookup_tools: Iterable[str]) -> Check:
    """Fires when the model answers with no successful call to a lookup tool."""
    names = tuple(lookup_tools)

    def fn(s: ReviewState) -> Optional[str]:
        return None if s.called(names) else LOOK_NUDGE
    return Check("looked_up", fn)


_ACT = (r"enviar|mandar|criar|marcar|agendar|adicionar|anotar|mover|remarcar|apagar|excluir|remover|"
        r"deletar|cancelar|colocar|registrar|salvar|avisar|bloquear|reservar|"
        r"send|create|schedule|add|move|delete|remove|cancel|save|book|email")
_PROMISE = re.compile(rf"\b(?:vou|irei|vamos|i will|i'll|let me)\s+(?:j[aá]\s+|agora\s+|te\s+|lhe\s+)?(?:{_ACT})\w*",
                      re.I)

PROMISE_NUDGE = ("You said you would do it ({said!r}) but did not call the tool. Do it now with the "
                 "tool, or, if it cannot be done, tell the user why.")


def did_what_it_said(write_tools: Iterable[str]) -> Check:
    """Fires when the answer announces an action ("vou enviar…") and no write tool succeeded."""
    names = tuple(write_tools)

    def fn(s: ReviewState) -> Optional[str]:
        m = _PROMISE.search(s.answer or "")
        if not m or s.called(names):
            return None
        return PROMISE_NUDGE.format(said=m.group(0))
    return Check("did_what_it_said", fn)


def first_nudge(checks: Iterable[Check], state: ReviewState, fired: set[str]) -> Optional[tuple[str, str]]:
    """(check name, nudge) for the first check not yet fired that fires, else None."""
    for c in checks:
        if c.name in fired:
            continue
        msg = c(state)
        if msg:
            return c.name, msg
    return None
