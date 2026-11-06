"""Resolved dates for the model: a small calendar instead of date arithmetic.

Eval 010: given only "Today is Tuesday 2026-11-10", qwen3.5:4b put "sexta"
(Friday) on 2026-11-14 or 15 in 11 of ReAct's 21 failures, and every other
strategy failed the same requests. Same lesson as input extraction: give the
model the fact, do not ask it to compute it. `calendar_note` lists this week
and next week with their weekdays, in Portuguese and English, for the prompt.

Two earlier versions failed in different ways:
- a flat 14-day list gave two Fridays, and the model put "sexta" on the later;
- a 7-day list ("use its date from this list") ended on Tuesday the 17th, so
  "quinta da semana que vem (dia 19)" was created on 2026-11-17, a listed
  next-week date, in 3 of 3 held-out runs.
So the weeks are separate, labelled lines ("this week" / "next week"), and a
date the user states ("dia 19") wins over the list.
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Optional

WEEKDAYS_EN = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
WEEKDAYS_PT = ("segunda", "terça", "quarta", "quinta", "sexta", "sábado", "domingo")


def weekday_label(d: date) -> str:
    return f"{WEEKDAYS_EN[d.weekday()]} ({WEEKDAYS_PT[d.weekday()]})"


def _day(d: date, today: date) -> str:
    tag = {0: " (today)", 1: " (tomorrow)", 2: " (depois de amanhã)"}.get((d - today).days, "")
    return f"{WEEKDAYS_PT[d.weekday()]} ({WEEKDAYS_EN[d.weekday()]}) = {d.isoformat()}{tag}"


def calendar_note(today: date, *, weeks: int = 2, time: Optional[str] = None) -> str:
    """'Today is Tuesday (terça) 2026-11-10, 09:00. This week: ... Next week (semana que vem): ...'

    `weeks`: this week (from today to Sunday) plus `weeks - 1` full weeks,
    each on its own labelled line, so a weekday name maps to one date per
    line and "next week" has a line of its own.
    """
    head = f"Today is {weekday_label(today)} {today.isoformat()}" + (f", {time}" if time else "") + "."
    monday = today - timedelta(days=today.weekday())
    names = ["This week", "Next week (semana que vem)"] + [f"In {n} weeks" for n in range(2, weeks)]
    lines = []
    for w in range(max(weeks, 1)):
        start = today if w == 0 else monday + timedelta(weeks=w)
        days = [start + timedelta(days=n) for n in range((monday + timedelta(weeks=w, days=7) - start).days)]
        lines.append(f"{names[w]}: " + ", ".join(_day(d, today) for d in days) + ".")
    rule = ("A weekday on its own (\"sexta\", \"na quinta\", \"próxima segunda\") means its first date "
            "after today; \"da semana que vem\" / \"next week\" means the next-week line. If the request "
            "states the date itself (\"dia 19\"), use that date. Copy dates from here, do not compute them.")
    return "\n".join([head, *lines, rule])
