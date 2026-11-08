"""The confirmation gate: a write runs only after the user said yes to it.

Customer-service policies (tau-bench retail and airline: "obtain explicit
user confirmation (yes) to proceed" before any action that updates the
database) ask the model to list the action and wait for a yes. A small
model reads that rule in a long policy and still acts first. The lesson of
eval 010 is that a rule enforced at the tool beats the same rule in the
prompt, so this gate refuses a write unless the user's latest message is a
yes. The yes covers the writes of the agent turn that follows it (the user
confirms the actions the agent listed: "Yes, cancel both"), and lapses with
the next user message unless that one is a yes too.

v1 (eval 011, first run) let one yes cover one write. Half its refusals
came right after a yes: the second of two confirmed cancellations, or a
retry after the first write failed in the environment ("non-pending order
cannot be modified"). The model asked again, the user said "I already said
yes", and some of those conversations failed.

The caller feeds the gate the user's messages (`user_said`), since they
arrive between agent turns.
"""

from __future__ import annotations

import re
from typing import Any, Callable, Iterable, Mapping, Optional

_YES = re.compile(r"\b(yes|yeah|yep|yup|sure|confirm(ed)?|go ahead|proceed|please do|do it|ok(ay)?|correct|"
                  r"that'?s (right|correct|fine)|sounds good|absolutely|definitely|sim|pode)\b", re.I)
_NO = re.compile(r"\b(no|nope|don'?t|do not|wait|hold on|cancel that|not yet|nao)\b", re.I)

NOT_CONFIRMED = ("not done: this changes the user's account or bookings, and the user has not confirmed it. "
                 "First tell the user exactly what you are about to do (the items, amounts and payment "
                 "method) and ask for an explicit yes; call this tool only after they say yes.")


def is_yes(text: str) -> bool:
    return bool(_YES.search(text or "")) and not _NO.search(text or "")


class ConfirmGate:
    def __init__(self, is_write: Callable[[str], bool], yes: Callable[[str], bool] = is_yes):
        self.is_write, self.yes = is_write, yes
        self.confirmed = False

    def user_said(self, text: str) -> None:
        self.confirmed = self.yes(text)

    def check(self, tool: Any, args: Mapping[str, Any]) -> Optional[str]:
        return None if not self.is_write(tool.name) or self.confirmed else NOT_CONFIRMED

    def observe(self, tool: Any, args: Mapping[str, Any], ok: bool, value: Any) -> None:
        pass                                # the yes holds until the next user message


def write_prefixes(prefixes: Iterable[str]) -> Callable[[str], bool]:
    p = tuple(prefixes)
    return lambda name: name.startswith(p)
