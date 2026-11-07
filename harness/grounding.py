"""Provenance checks: a value sent to a tool must come from somewhere.

Eval 010: `find_contact("Rafael")` returned `[]`, and the model sent the
email anyway, to an address it made up (`rafael@exemplo.com`), then told
the user it was sent, in 3 of 3 ReAct runs. Nothing failed, so nothing
could catch it.

A tool declares which arguments must be grounded (`Tool.grounded`, e.g.
`("to",)` for `send_email`). Before such a call runs, every value in those
arguments (a comma-separated string is split into its parts) must appear in
something the model was given: the request, the system/user messages, or an
earlier tool result. If one does not, the call is not made and the model gets
an error it can act on: look the value up, or tell the user it was not found.

The check is textual (case-insensitive substring), which is cheap and has
no false negatives for copied values. It only applies to the arguments a
tool declares, so tools without `grounded` behave as before.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Optional

_SPLIT = re.compile(r"[,;\n]")


def _text(v: Any) -> str:
    return v if isinstance(v, str) else json.dumps(v, ensure_ascii=False, default=str)


def atoms(v: Any) -> list[str]:
    """The individual values in an argument: 'a@x.com, b@y.com' -> both."""
    if v is None:
        return []
    if isinstance(v, (list, tuple)):
        return [a for x in v for a in atoms(x)]
    if isinstance(v, dict):
        return [a for x in v.values() for a in atoms(x)]
    if isinstance(v, str):
        return [p.strip() for p in _SPLIT.split(v) if p.strip()]
    return [str(v)]


def _alnum(s: str) -> str:
    return re.sub(r"[^0-9a-z]", "", s.lower())


@dataclass
class Grounding:
    """What the model has been given so far, in this run."""
    sources: list[str] = field(default_factory=list)

    @classmethod
    def from_texts(cls, texts: Iterable[str]) -> "Grounding":
        return cls([t for t in texts if t])

    def add(self, value: Any) -> None:
        self.sources.append(_text(value))

    def seen(self, atom: str) -> bool:
        a = atom.lower()
        if any(a in s.lower() for s in self.sources):
            return True
        # Punctuation the tool's format adds is not invented: the user typed
        # "W5442520" and the tool wants "#W5442520" (eval 011, tau-bench).
        k = _alnum(a)
        return len(k) >= 4 and any(k in _alnum(s) for s in self.sources)

    def check(self, grounded: Iterable[str], args: Mapping[str, Any]) -> Optional[str]:
        """None if every grounded value was seen, else an error for the model."""
        problems = []
        for name in grounded:
            missing = [a for a in atoms(args.get(name)) if not self.seen(a)]
            if missing:
                problems.append(f"`{name}` = {', '.join(repr(m) for m in missing)}")
        if not problems:
            return None
        return ("not sent: " + "; ".join(problems) + " did not come from the request or from any "
                "tool result. Use a value a tool returned (look it up first), or, if it cannot be "
                "found, tell the user instead of guessing.")
