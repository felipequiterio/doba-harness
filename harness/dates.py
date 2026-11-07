"""Resolved dates for the model: a small calendar instead of date arithmetic.

Eval 010: given only "Today is Tuesday 2026-11-10", qwen3.5:4b put "sexta"
(Friday) on 2026-11-14 or 15 in 11 of ReAct's 21 failures, and every other
strategy failed the same requests. Same lesson as input extraction: give the
model the fact, do not ask it to compute it. `calendar_note` lists this week
and next week with their weekdays, in Portuguese and English, for the prompt.
`date_calc` / `date_tool` do the arithmetic a list cannot: a date plus N days
or weeks, days between dates, a clock time plus a duration, total hours.

Two earlier versions failed in different ways:
- a flat 14-day list gave two Fridays, and the model put "sexta" on the later;
- a 7-day list ("use its date from this list") ended on Tuesday the 17th, so
  "quinta da semana que vem (dia 19)" was created on 2026-11-17, a listed
  next-week date, in 3 of 3 held-out runs.
So the weeks are separate, labelled lines ("this week" / "next week"), and a
date the user states ("dia 19") wins over the list.
"""

from __future__ import annotations

import re as _re
from dataclasses import dataclass as _dataclass
from datetime import date, timedelta
from typing import Optional

from .tools import Tool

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


# --- date and time arithmetic as a tool --------------------------------------
#
# Eval 010, v3: with a calendar note and a calculator, qwen3.5:4b still got
# "dia 18 + duas semanas" (11-28 for 12-02), "dias até 04/12" (5, 16, 25 for
# 24) and meeting hours from start/end times wrong, and the calculator made
# clock times worse (18:40 + 1:35 as 18.67 + 1.58). `date_calc` evaluates one
# expression over dates, clock times and durations, so none of that is done
# by the model.


class DateCalcError(ValueError):
    """An expression date_calc cannot evaluate; the message is for the model."""


@_dataclass(frozen=True)
class _V:
    kind: str          # date | clock | dur (minutes) | days | num
    v: object


_TOKEN = _re.compile(r"""\s*(?:
    (?P<date>\d{4}-\d{2}-\d{2})
  | (?P<hm>\d{1,2}h\d{2}(?:min)?)                 # 1h35
  | (?P<clock>\d{1,2}:\d{2})                      # 18:40
  | (?P<dur>\d+(?:\.\d+)?\s*(?:weeks?|w|semanas?|days?|d|dias?|hours?|h|horas?|minutes?|mins?|minutos?|m)\b)
  | (?P<num>\d+(?:\.\d+)?)
  | (?P<op>[-+*/()])
)""", _re.X | _re.I)

_UNIT_MIN = {"w": 7 * 1440, "d": 1440, "h": 60, "m": 1}


def _unit(u: str) -> str:
    u = u.lower()
    if u.startswith(("w", "sem")):
        return "w"
    if u.startswith(("d", "dia")):
        return "d"
    if u.startswith(("h", "hora")):
        return "h"
    return "m"


def _tokens(expr: str) -> list[tuple[str, str]]:
    out, pos, s = [], 0, expr.strip()
    while pos < len(s):
        m = _TOKEN.match(s, pos)
        if not m or m.end() == pos:
            rest = s[pos:pos + 12]
            hint = (" Units like km, R$ or %: write plain numbers." if _re.match(r"\s*[a-zA-Z$%]", rest)
                    and not _re.match(r"\s*\d", rest) else "")
            raise DateCalcError(f"cannot read {rest!r}: use YYYY-MM-DD dates, HH:MM times, durations "
                                f"like 14d, 2w, 1h35, 90min, plain numbers, and + - * / ( ).{hint}")
        kind = m.lastgroup
        out.append((kind, m.group(kind).strip()))
        pos = m.end()
    return out


def _atom(kind: str, text: str) -> _V:
    if kind == "date":
        try:
            return _V("date", date.fromisoformat(text))
        except ValueError:
            raise DateCalcError(f"not a real date: {text}")
    if kind == "clock":
        h, mi = (int(x) for x in text.split(":"))
        if mi >= 60:
            raise DateCalcError(f"not a time: {text}")
        return _V("clock", h * 60 + mi)
    if kind == "hm":
        h, mi = _re.match(r"(\d+)h(\d+)", text.lower()).groups()
        return _V("dur", int(h) * 60 + int(mi))
    if kind == "dur":
        n, u = _re.match(r"([\d.]+)\s*([a-zà-ú]+)", text.lower()).groups()
        u = _unit(u)
        if u in ("w", "d"):
            return _V("days", float(n) * (7 if u == "w" else 1))
        return _V("dur", float(n) * _UNIT_MIN[u])
    return _V("num", float(text))


def _combine(a: _V, op: str, b: _V) -> _V:
    if op in "*/":
        return _scale(a, op, b)
    k = (a.kind, b.kind)
    sign = 1 if op == "+" else -1
    if k in (("date", "days"), ("date", "num")):
        if float(b.v) != int(b.v):
            raise DateCalcError("days must be whole")
        return _V("date", a.v + timedelta(days=sign * int(b.v)))
    if k in (("days", "date"), ("num", "date")) and op == "+":
        return _combine(b, "+", a)
    if k == ("date", "date") and op == "-":
        return _V("days", float((a.v - b.v).days))
    if k == ("clock", "clock"):
        return _V("dur", float(a.v - b.v)) if op == "-" else _V("clock", a.v + b.v)
    if k == ("clock", "dur"):
        return _V("clock", a.v + sign * b.v)
    if k == ("dur", "clock") and op == "+":
        return _V("clock", a.v + b.v)
    if k in (("dur", "dur"), ("days", "days"), ("num", "num")):
        return _V(a.kind, a.v + sign * b.v)
    if k in (("days", "num"), ("num", "days")):
        return _V("days", a.v + sign * b.v)
    hint = ""
    if "date" in k and ("dur" in k or "clock" in k):
        # 010 v4: "2026-11-13 + 30min" for back-to-back meetings on a date.
        hint = (" A date has no time of day: keep the date, and do the time part on clock "
                "times (e.g. 09:00 + 30min).")
    raise DateCalcError(f"cannot {'add' if op == '+' else 'subtract'} a {b.kind} "
                        f"{'to' if op == '+' else 'from'} a {a.kind}.{hint}")


def _scale(a: _V, op: str, b: _V) -> _V:
    """* and /: numbers, and a duration or a day count scaled by a number."""
    k = (a.kind, b.kind)
    if op == "/" and float(b.v) == 0:
        raise DateCalcError("division by zero")
    if k == ("num", "num"):
        return _V("num", a.v * b.v if op == "*" else a.v / b.v)
    if a.kind in ("dur", "days") and b.kind == "num":
        return _V(a.kind, a.v * b.v if op == "*" else a.v / b.v)
    if k in (("num", "dur"), ("num", "days")) and op == "*":
        return _V(b.kind, a.v * b.v)
    if k in (("dur", "dur"), ("days", "days")) and op == "/":
        return _V("num", a.v / b.v)
    raise DateCalcError(f"cannot {'multiply' if op == '*' else 'divide'} a {a.kind} by a {b.kind}")


def _eval(toks: list[tuple[str, str]]) -> _V:
    pos = 0

    def atom() -> _V:
        nonlocal pos
        if pos >= len(toks):
            raise DateCalcError("expression ends too early")
        kind, text = toks[pos]
        pos += 1
        if kind == "op" and text == "(":
            v = expr()
            if pos >= len(toks) or toks[pos] != ("op", ")"):
                raise DateCalcError("missing )")
            pos += 1
            return v
        if kind == "op":
            raise DateCalcError(f"unexpected {text!r}")
        return _atom(kind, text)

    def binary(sub, ops: str):
        def level() -> _V:
            nonlocal pos
            v = sub()
            while pos < len(toks) and toks[pos][0] == "op" and toks[pos][1] in ops:
                op = toks[pos][1]
                pos += 1
                v = _combine(v, op, sub())
            return v
        return level

    term = binary(atom, "*/")
    expr = binary(term, "+-")

    v = expr()
    if pos != len(toks):
        raise DateCalcError(f"unexpected {toks[pos][1]!r}")
    return v


def _fmt_dur(minutes: float) -> str:
    m = round(minutes)
    sign, m = ("-" if m < 0 else ""), abs(m)
    return f"{sign}{m // 60}h{m % 60:02d} ({sign}{m} min, {sign}{m / 60:.2f} h)"


def date_calc(expr: str) -> str:
    """'2026-11-18 + 2w' -> '2026-12-02 (quarta / Wednesday)'; '18:40 + 1h35' -> '20:15'."""
    if not isinstance(expr, str) or not expr.strip():
        raise DateCalcError("empty expression")
    v = _eval(_tokens(expr))
    if v.kind == "date":
        return f"{v.v.isoformat()} ({WEEKDAYS_PT[v.v.weekday()]} / {WEEKDAYS_EN[v.v.weekday()]})"
    if v.kind == "clock":
        days, m = divmod(round(v.v), 1440)
        return f"{m // 60:02d}:{m % 60:02d}" + (f" (+{days} day{'s' if days > 1 else ''})" if days > 0
                                                 else f" ({days} day)" if days < 0 else "")
    if v.kind == "dur":
        return _fmt_dur(v.v)
    if v.kind == "days":
        n = v.v
        weeks = f" ({n / 7:g} week{'' if abs(n) == 7 else 's'})" if n and n % 7 == 0 else ""
        return f"{n:g} day{'' if abs(n) == 1 else 's'}" + weeks
    return f"{round(v.v, 6):g}"


DATE_CALC_DESC = ("Date and time arithmetic: evaluate ONE expression. Dates YYYY-MM-DD, clock times HH:MM, "
                  "durations like 14d, 2w, 1h35, 90min, plain numbers; + - * / and parentheses. Examples: "
                  "'2026-11-18 + 2w' -> a date; '2026-12-04 - 2026-11-10' -> days between; "
                  "'18:40 + 1h35' -> a clock time; '(10:30 - 09:00) + (16:15 - 14:00)' -> total duration; "
                  "'09:00 + 3 * 30min' -> a clock time; '360 / 12 * 6.29' -> a number. "
                  "Use it instead of computing dates, days, times or hours yourself.")


def date_tool(name: str = "date_calc") -> Tool:
    """`date_calc` as a native tool (errors come back as DateCalcError messages)."""
    return Tool(name=name, description=DATE_CALC_DESC,
                parameters={"type": "object",
                            "properties": {"expr": {"type": "string",
                                                    "description": "e.g. 2026-11-18 + 2w"}},
                            "required": ["expr"]},
                fn=lambda expr: date_calc(expr))
