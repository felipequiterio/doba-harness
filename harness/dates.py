"""Resolved dates for the model: a small calendar instead of date arithmetic.

Eval 010: given only "Today is Tuesday 2026-11-10", qwen3.5:4b put "sexta"
(Friday) on 2026-11-14 or 15 in 11 of ReAct's 21 failures, and every other
strategy failed the same requests. Same lesson as input extraction: give the
model the fact, do not ask it to compute it. `calendar_note` lists the next
days with their weekday, in Portuguese and English, for the prompt.
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Optional

WEEKDAYS_EN = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
WEEKDAYS_PT = ("segunda", "terça", "quarta", "quinta", "sexta", "sábado", "domingo")


def weekday_label(d: date) -> str:
    return f"{WEEKDAYS_EN[d.weekday()]} ({WEEKDAYS_PT[d.weekday()]})"


def calendar_note(today: date, *, days: int = 7, time: Optional[str] = None) -> str:
    """'Today is Tuesday (terça) 2026-11-10, 09:00. ... quinta (Thursday) = 2026-11-12; sexta (Friday) = 2026-11-13; ...'

    Seven days by default, so each weekday name maps to exactly one date (a
    14-day list gave two Fridays, and the model then put "sexta" on the later
    one). The days after this Sunday are marked "next week".
    """
    head = f"Today is {weekday_label(today)} {today.isoformat()}" + (f", {time}" if time else "") + "."
    week_end = today + timedelta(days=6 - today.weekday())
    items = []
    for n in range(1, days + 1):
        d = today + timedelta(days=n)
        tags = (["tomorrow"] if n == 1 else []) + (["next week"] if d > week_end else [])
        items.append(f"{WEEKDAYS_PT[d.weekday()]} ({WEEKDAYS_EN[d.weekday()]}) = {d.isoformat()}"
                     + (f" ({', '.join(tags)})" if tags else ""))
    return (head + f" This week ends on Sunday {week_end.isoformat()}. When the request names a day, "
            "use its date from this list, do not compute it: " + "; ".join(items) + ".")
