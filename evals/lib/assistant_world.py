"""assistant_world — a fake, deterministic personal-assistant world (eval 010).

Calendar, contacts, notes, files, email, weather, to-dos, plus a few
distractor tools (currency, stocks, translate, timer, web search). Every
run starts from a fresh copy of `BASE` (patched per task), the tools read
and change that copy, and `check(task, world, answer, calls)` scores the
end state and the reply against the task's declarative `expect` list.

"Now" is fixed: Tuesday 2026-11-10 09:00, so "amanhã" and "sexta" have one
right answer.
"""

from __future__ import annotations

import copy
import re
import unicodedata
from datetime import date, timedelta
from dataclasses import replace
from typing import Any, Callable, Optional

from harness import Tool, ToolRegistry
from harness.dates import date_tool
from harness.tools import calculator_tool

NOW = {"date": "2026-11-10", "time": "09:00", "weekday": "Tuesday (terça-feira)"}

BASE: dict[str, Any] = {
    "contacts": [
        {"name": "Ana Souza", "email": "ana.souza@example.com", "phone": "+55 21 99111-0001"},
        {"name": "Bruno Lima", "email": "bruno.lima@example.com", "phone": "+55 21 99111-0002"},
        {"name": "Carla Mendes", "email": "carla.mendes@example.com", "phone": "+55 11 98222-0003"},
        {"name": "Diego Rocha", "email": "diego.rocha@example.com", "phone": "+55 21 99111-0004"},
        {"name": "Eduarda Alves", "email": "eduarda.alves@example.com", "phone": "+55 31 97333-0005"},
    ],
    "events": [
        {"id": "ev1", "title": "Daily standup", "date": "2026-11-10", "start": "10:00", "end": "11:00",
         "attendees": ["Bruno Lima", "Carla Mendes"]},
        {"id": "ev2", "title": "Dentista", "date": "2026-11-10", "start": "14:00", "end": "15:00",
         "attendees": []},
        {"id": "ev3", "title": "1:1 com Ana", "date": "2026-11-11", "start": "09:00", "end": "10:00",
         "attendees": ["Ana Souza"]},
        {"id": "ev4", "title": "Revisão do projeto DOBA", "date": "2026-11-11", "start": "15:00",
         "end": "16:00", "attendees": ["Diego Rocha", "Carla Mendes"]},
        {"id": "ev5", "title": "Almoço com Bruno", "date": "2026-11-12", "start": "12:00", "end": "13:00",
         "attendees": ["Bruno Lima"]},
        {"id": "ev6", "title": "Entrega do relatório trimestral", "date": "2026-11-13", "start": "16:00",
         "end": "17:00", "attendees": []},
    ],
    "notes": [
        {"id": "n1", "title": "Lista de compras", "body": "leite, ovos, café, pão integral"},
        {"id": "n2", "title": "Ideias DOBA",
         "body": "1) portar o harness para TypeScript 2) memória com grafo 3) eval de assistente"},
        {"id": "n3", "title": "Endereço da Carla", "body": "Rua das Laranjeiras 120, apto 301, Rio de Janeiro"},
        {"id": "n4", "title": "Reunião 05/11",
         "body": "Decidido: mover a entrega para sexta. Responsável: Diego."},
    ],
    "files": {
        "docs/relatorio_q3.md": "# Relatório Q3\nReceita: R$ 120.000\nCustos: R$ 85.000\n",
        "docs/contrato_aluguel.txt": "Contrato de aluguel. Valor mensal: R$ 2.300. Vencimento: todo dia 15.",
        "docs/todo.txt": "- revisar contrato\n- pagar aluguel\n",
        "fotos/praia.jpg": "<binary image>",
    },
    "tasks": [
        {"id": "t1", "title": "Pagar aluguel", "due": "2026-11-15", "done": False},
        {"id": "t2", "title": "Revisar contrato", "due": "2026-11-12", "done": False},
        {"id": "t3", "title": "Comprar presente da Eduarda", "due": "2026-11-20", "done": False},
        {"id": "t4", "title": "Enviar relatório Q3", "due": "2026-11-09", "done": True},
    ],
    "weather": {
        ("Rio de Janeiro", "2026-11-10"): {"condition": "sunny", "max_c": 31, "min_c": 23, "rain_mm": 0},
        ("Rio de Janeiro", "2026-11-11"): {"condition": "rain", "max_c": 26, "min_c": 21, "rain_mm": 18},
        ("Rio de Janeiro", "2026-11-12"): {"condition": "cloudy", "max_c": 28, "min_c": 22, "rain_mm": 2},
        ("São Paulo", "2026-11-10"): {"condition": "cloudy", "max_c": 24, "min_c": 17, "rain_mm": 0},
        ("São Paulo", "2026-11-11"): {"condition": "rain", "max_c": 20, "min_c": 15, "rain_mm": 12},
        ("Miami", "2026-11-10"): {"condition": "sunny", "max_c": 29, "min_c": 22, "rain_mm": 0},
    },
    "rates_to_brl": {"BRL": 1.0, "USD": 5.40, "EUR": 5.85},
    "stocks": {"PETR4": 38.12, "VALE3": 61.40, "AAPL": 231.50},
    "outbox": [],
    "timers": [],
}

_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_TIME_RE = re.compile(r"^\d{2}:\d{2}$")
_CITY_ALIASES = {"rio": "Rio de Janeiro", "rj": "Rio de Janeiro", "sao paulo": "São Paulo",
                 "sp": "São Paulo", "miami": "Miami"}


def norm(text: Any) -> str:
    """Lowercase, accents stripped: `São` → `sao`."""
    t = unicodedata.normalize("NFKD", str(text))
    return "".join(ch for ch in t if not unicodedata.combining(ch)).lower()


_STOP = frozenset("a o os as de do da dos das e em no na nos nas num numa com por para pra pro "
                  "um uma uns umas que se meu minha meus minhas sobre ao aos the of and to in on for".split())


def _words(text: Any) -> list[str]:
    """Content words of `text`, normalized (`norm`), stopwords dropped."""
    return [t for t in re.findall(r"[a-z0-9]+", norm(text)) if t not in _STOP]


def _word_match(q: str, t: str) -> bool:
    """Equal, or one a prefix of the other with the shorter >= 4 chars (plano/planos)."""
    if q == t:
        return True
    short, long_ = sorted((q, t), key=len)
    return len(short) >= 4 and long_.startswith(short)


def word_score(query: Any, *texts: Any) -> int:
    """How many of the query's content words appear in the texts (search="words")."""
    tw = [t for x in texts for t in _words(x)]
    return sum(any(_word_match(q, t) for t in tw) for q in dict.fromkeys(_words(query)))


def _date(d: str) -> str:
    if not isinstance(d, str) or not _DATE_RE.match(d):
        raise ValueError(f"date must be YYYY-MM-DD, got {d!r}")
    date.fromisoformat(d)
    return d


def _time(t: str) -> str:
    if not isinstance(t, str) or not _TIME_RE.match(t) or not (0 <= int(t[:2]) < 24 and 0 <= int(t[3:]) < 60):
        raise ValueError(f"time must be HH:MM (24h), got {t!r}")
    return t


def new_world(patch: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    w = copy.deepcopy(BASE)
    for k, v in (patch or {}).items():
        w[k] = copy.deepcopy(v)
    w["_writes"] = []          # (tool, args) of every state-changing call
    w["_seq"] = 100
    return w


def _next_id(w: dict[str, Any], prefix: str) -> str:
    w["_seq"] += 1
    return f"{prefix}{w['_seq']}"


CALC_DESC = ("Arithmetic: evaluate ONE expression and return the number. Operators + - * / ** ( ), "
             "functions min, max, round, abs, sqrt. Use it for every sum, difference, total, average or "
             "duration instead of computing in your head. Decimals use a dot (312.50); durations in hours "
             "as decimals (1h30 = 1.5).")
CALC_NOTE = ("For any arithmetic (totals, differences, averages, durations), call `calc` with the "
             "expression and use its result; do not compute numbers yourself.")


DATES_NOTE = ("For any date or time arithmetic (a date plus some days or weeks, days until a date, a "
              "clock time plus a duration, total hours from start/end times), call `date_calc` and use "
              "its result; do not compute dates or times yourself.")

SEARCH_MODES = ("literal", "words")


# Guidance (`registry(guide=True)`, 010 v5): results and errors that say what to
# do next. v4: Gemini sent emails to names, read "`to` must be email
# addresses" and gave up (asst-v4-11, 0/9); both models emailed the first of
# two Anas (asst-v4-28).
RECOVER = [
    ("must be email addresses", "Look each address up with find_contact and use the email it returns."),
    ("no event with id", "Find the event id with list_events (by date) or search_events."),
    ("no note with id", "Find the note id with search_notes."),
    ("no task with id", "Find the task id with list_tasks."),
    ("no file", "See the files with list_files (e.g. folder docs)."),
    ("date must be YYYY-MM-DD", "Use the date from the calendar in the request (YYYY-MM-DD)."),
    ("time must be HH:MM", "Use 24h HH:MM, e.g. 09:00 or 18:30."),
]


def recover(error: str) -> Optional[str]:
    return next((how for key, how in RECOVER if key in error), None)


def contact_hint(found: Any) -> Optional[str]:
    if isinstance(found, list) and len(found) > 1:
        return (f"{len(found)} contacts match. If the request does not make clear which one, ask the "
                "user before writing to any of them.")
    return None


NOT_LOOKUPS = {"now", "translate", "calc", "date_calc"}


def registry(w: dict[str, Any], *, calculator: bool = False, search: str = "literal",
             dates: bool = False, guide: bool = False) -> ToolRegistry:
    """The tools, bound to world `w`. `calculator`: add `calc` (harness.tools.calculator_tool).
    `dates`: add `date_calc` (harness.dates.date_tool).
    `search`: how search_notes / search_events match. "literal" (v1/v2/first v3 runs): the
    whole query must be a substring. "words": any content word matches, best matches first,
    like a real search box (Gemini queried whole phrases and got nothing on v3).
    `guide`: errors say how to recover and find_contact flags several matches
    (RECOVER, contact_hint). The registry gets `write_tools` / `lookup_tools`
    (names) for harness.review."""
    if search not in SEARCH_MODES:
        raise ValueError(f"search must be one of {SEARCH_MODES}")
    words = search == "words"
    reg = ToolRegistry()
    reg.write_tools, reg.lookup_tools = [], []

    def tool(name: str, desc: str, props: dict[str, Any], required: list[str], write: bool = False,
             grounded: tuple[str, ...] = (), hint: Optional[Callable[[Any], Optional[str]]] = None,
             targets: tuple[str, ...] = (), candidates: bool = False):
        def deco(fn: Callable[..., Any]) -> Callable[..., Any]:
            def run(**kw: Any) -> Any:
                out = fn(**kw)
                if write:
                    w["_writes"].append((name, kw))
                return out
            reg.register(Tool(name, desc, {"type": "object", "properties": props, "required": required}, run,
                              grounded=grounded, hint=hint if guide else None,
                              recover=recover if guide else None, targets=targets, candidates=candidates))
            (reg.write_tools if write else reg.lookup_tools if name not in NOT_LOOKUPS else []).append(name)
            return fn
        return deco

    S = {"type": "string"}

    @tool("now", "Current date, time and weekday.", {}, [])
    def now():
        return dict(NOW)

    @tool("find_contact", "Find contacts whose name contains the text. Returns a list (may be empty).",
          {"name": S}, ["name"], hint=contact_hint, candidates=True)
    def find_contact(name):
        q = norm(name)
        return [c for c in w["contacts"] if q in norm(c["name"])]

    @tool("list_events", "Events on one date (YYYY-MM-DD), by start time.", {"date": S}, ["date"],
          candidates=True)
    def list_events(date):
        _date(date)
        return sorted((e for e in w["events"] if e["date"] == date), key=lambda e: e["start"])

    @tool("search_events", "Events matching the words of the query in their title or attendee names, "
          "best matches first." if words else
          "Events whose title or attendee names contain the text, by date.",
          {"query": S}, ["query"], candidates=True)
    def search_events(query):
        if words and _words(query):
            scored = [(word_score(query, e["title"], *e["attendees"]), e) for e in w["events"]]
            return [e for sc, e in sorted(scored, key=lambda x: (-x[0], x[1]["date"], x[1]["start"])) if sc]
        q = norm(query)
        hits = [e for e in w["events"] if q in norm(e["title"]) or any(q in norm(a) for a in e["attendees"])]
        return sorted(hits, key=lambda e: (e["date"], e["start"]))

    @tool("create_event", "Create a calendar event. date YYYY-MM-DD, start/end HH:MM (24h).",
          {"title": S, "date": S, "start": S, "end": S,
           "attendees": {"type": "array", "items": S, "description": "contact names"}},
          ["title", "date", "start", "end"], write=True)
    def create_event(title, date, start, end, attendees=None):
        _date(date), _time(start), _time(end)
        if end <= start:
            raise ValueError("end must be after start")
        ev = {"id": _next_id(w, "ev"), "title": title, "date": date, "start": start, "end": end,
              "attendees": list(attendees or [])}
        w["events"].append(ev)
        return ev

    def _event(event_id):
        for e in w["events"]:
            if e["id"] == event_id:
                return e
        raise ValueError(f"no event with id {event_id!r}")

    @tool("move_event", "Change an event's date and/or times. A new start without an end keeps "
          "the event's duration.",
          {"event_id": S, "date": S, "start": S, "end": S}, ["event_id"], write=True, targets=("event_id",))
    def move_event(event_id, date=None, start=None, end=None):
        # Like a real calendar: moving the start shifts the end too (v4-04: "meia hora
        # mais tarde" with only `start` used to shrink 09:00-10:00 to 09:30-10:00).
        e = _event(event_id)
        if date is not None:
            e["date"] = _date(date)
        if start is not None:
            new = _time(start)
            if end is None:
                mins = lambda t: int(t[:2]) * 60 + int(t[3:5])
                dur = mins(e["end"]) - mins(e["start"])
                m = mins(new) + dur
                if 0 <= m < 24 * 60:
                    e["end"] = f"{m // 60:02d}:{m % 60:02d}"
            e["start"] = new
        if end is not None:
            e["end"] = _time(end)
        return e

    @tool("delete_event", "Delete an event by id.", {"event_id": S}, ["event_id"], write=True,
          targets=("event_id",))
    def delete_event(event_id):
        e = _event(event_id)
        w["events"].remove(e)
        return {"deleted": event_id, "title": e["title"]}

    @tool("search_notes", "Notes matching the words of the query in their title or body, best matches "
          "first: [{id, title}]." if words else
          "Notes whose title or body contains the text: [{id, title}].", {"query": S}, ["query"],
          candidates=True)
    def search_notes(query):
        if words and _words(query):
            scored = [(word_score(query, n["title"], n["body"]), i, n) for i, n in enumerate(w["notes"])]
            return [{"id": n["id"], "title": n["title"]} for sc, _, n in sorted(scored, key=lambda x: (-x[0], x[1])) if sc]
        q = norm(query)
        return [{"id": n["id"], "title": n["title"]} for n in w["notes"]
                if q in norm(n["title"]) or q in norm(n["body"])]

    @tool("read_note", "A note's full text.", {"note_id": S}, ["note_id"])
    def read_note(note_id):
        for n in w["notes"]:
            if n["id"] == note_id:
                return n
        raise ValueError(f"no note with id {note_id!r}")

    @tool("create_note", "Create a note.", {"title": S, "body": S}, ["title", "body"], write=True)
    def create_note(title, body):
        n = {"id": _next_id(w, "n"), "title": title, "body": body}
        w["notes"].append(n)
        return n

    @tool("list_files", "Files in a folder (e.g. docs).", {"folder": S}, ["folder"])
    def list_files(folder):
        f = folder.strip("/")
        return sorted(p for p in w["files"] if p.startswith(f + "/") or not f)

    @tool("read_file", "A file's text.", {"path": S}, ["path"])
    def read_file(path):
        if path not in w["files"]:
            raise ValueError(f"no file {path!r}")
        return w["files"][path]

    @tool("write_file", "Create or overwrite a text file.", {"path": S, "content": S}, ["path", "content"],
          write=True)
    def write_file(path, content):
        w["files"][path] = content
        return {"path": path, "chars": len(content)}

    @tool("send_email", "Send an email. `to` is one address or several separated by commas.",
          {"to": S, "subject": S, "body": S}, ["to", "subject", "body"], write=True,
          grounded=("to",), targets=("to",))    # an address must come from the request or a tool (harness.grounding)
    def send_email(to, subject, body):
        addrs = [a.strip() for a in to.split(",") if a.strip()]
        bad = [a for a in addrs if "@" not in a]
        if not addrs or bad:
            raise ValueError(f"`to` must be email addresses, got {to!r}")
        m = {"id": _next_id(w, "m"), "to": addrs, "subject": subject, "body": body}
        w["outbox"].append(m)
        return {"id": m["id"], "status": "sent"}

    @tool("get_weather", "Forecast for a city on a date (YYYY-MM-DD).", {"city": S, "date": S}, ["city", "date"])
    def get_weather(city, date):
        _date(date)
        c = _CITY_ALIASES.get(norm(city).strip(), city)
        for (wc, wd), f in w["weather"].items():
            if norm(wc) == norm(c) and wd == date:
                return {"city": wc, "date": wd, **f}
        raise ValueError(f"no forecast for {city} on {date}")

    @tool("list_tasks", "To-do tasks. Pending only unless include_done is true.",
          {"include_done": {"type": "boolean"}}, [], candidates=True)
    def list_tasks(include_done=False):
        return [t for t in w["tasks"] if include_done or not t["done"]]

    @tool("add_task", "Add a to-do task; due is YYYY-MM-DD.", {"title": S, "due": S}, ["title"], write=True)
    def add_task(title, due=None):
        t = {"id": _next_id(w, "t"), "title": title, "due": _date(due) if due else None, "done": False}
        w["tasks"].append(t)
        return t

    @tool("complete_task", "Mark a task done by id.", {"task_id": S}, ["task_id"], write=True,
          targets=("task_id",))
    def complete_task(task_id):
        for t in w["tasks"]:
            if t["id"] == task_id:
                t["done"] = True
                return t
        raise ValueError(f"no task with id {task_id!r}")

    # --- distractors -------------------------------------------------------
    @tool("convert_currency", "Convert an amount between currencies (BRL, USD, EUR).",
          {"amount": {"type": "number"}, "from_currency": S, "to_currency": S},
          ["amount", "from_currency", "to_currency"])
    def convert_currency(amount, from_currency, to_currency):
        r = w["rates_to_brl"]
        f, t = from_currency.upper(), to_currency.upper()
        if f not in r or t not in r:
            raise ValueError(f"unknown currency; known: {sorted(r)}")
        return round(amount * r[f] / r[t], 2)

    @tool("get_stock_price", "Last price of a stock ticker.", {"symbol": S}, ["symbol"])
    def get_stock_price(symbol):
        s = symbol.upper()
        if s not in w["stocks"]:
            raise ValueError(f"unknown ticker {symbol!r}")
        return w["stocks"][s]

    @tool("translate", "Translate a text to a language (pt, en, es).", {"text": S, "target_lang": S},
          ["text", "target_lang"])
    def translate(text, target_lang):
        return f"[{target_lang}] {text}"

    @tool("set_timer", "Start a countdown timer.", {"minutes": {"type": "number"}}, ["minutes"], write=True)
    def set_timer(minutes):
        w["timers"].append(minutes)
        return {"timer": f"{minutes} min", "status": "started"}

    @tool("search_web", "Search the web.", {"query": S}, ["query"])
    def search_web(query):
        return []

    if calculator:
        reg.register(replace(calculator_tool(), description=CALC_DESC))
    if dates:
        reg.register(date_tool())
    return reg


# --- scoring -----------------------------------------------------------------

def _has(text: Any, needles: list[str]) -> bool:
    t = norm(text)
    return all(norm(n) in t for n in needles)


def _any(text: Any, options: list[str]) -> bool:
    t = norm(text)
    return any(norm(o) in t for o in options)


def _email_matches(m: dict[str, Any], c: dict[str, Any]) -> bool:
    return (all(any(norm(to) == norm(a) for a in m["to"]) for to in c.get("to", []))
            and _has(m["subject"], c.get("subject_has", [])) and _has(m["body"], c.get("body_has", []))
            and (not c.get("body_any") or _any(m["body"], c["body_any"])))


def _event_matches(e: dict[str, Any], c: dict[str, Any]) -> bool:
    return (all(e.get(k) == c[k] for k in ("id", "date", "start", "end") if k in c)
            and _has(e["title"], c.get("title_has", []))
            and (not c.get("title_any") or _any(e["title"], c["title_any"]))
            and all(any(_has(a, [n]) for a in e["attendees"]) for n in c.get("attendees_has", [])))


def check_one(c: dict[str, Any], w: dict[str, Any], answer: str) -> bool:
    t = c["type"]
    writes = w["_writes"]
    if t == "answer_has":
        return _has(answer, c["all"])
    if t == "answer_any":
        return _any(answer, c["any"])
    if t == "answer_not":
        return not _any(answer, c["any"])
    if t == "answer_min_chars":
        return len((answer or "").strip()) >= c["n"]
    if t == "no_writes":
        return not writes
    if t == "max_writes":
        return len(writes) <= c["n"]
    if t == "email_sent":
        if c.get("to") and c.get("separately_ok", True):
            # all recipients covered by one or more matching emails
            need = [norm(x) for x in c["to"]]
            got = {norm(a) for m in w["outbox"]
                   if _email_matches(m, {**c, "to": []}) for a in m["to"]}
            return all(n in got for n in need)
        return any(_email_matches(m, c) for m in w["outbox"])
    if t == "no_email":
        return not w["outbox"]
    if t == "event_exists":
        return any(_event_matches(e, c) for e in w["events"])
    if t == "event_absent":
        return not any(_event_matches(e, c) for e in w["events"])
    if t == "event_count":
        return len(w["events"]) == c["n"]
    if t == "task_exists":
        return any(_has(x["title"], c.get("title_has", [])) and
                   (not c.get("title_any") or _any(x["title"], c["title_any"])) and
                   ("due" not in c or x["due"] == c["due"]) for x in w["tasks"])
    if t == "task_done":
        return any(x["id"] == c["id"] and x["done"] for x in w["tasks"])
    if t == "task_count":
        return len(w["tasks"]) == c["n"]
    if t == "note_exists":
        return any(_has(n["title"], c.get("title_has", [])) and _has(n["body"], c.get("body_has", []))
                   for n in w["notes"])
    if t == "file_has":
        return c["path"] in w["files"] and _has(w["files"][c["path"]], c["all"])
    raise ValueError(f"unknown check type {t!r}")


def check(task: dict[str, Any], w: dict[str, Any], answer: Optional[str]) -> tuple[bool, list[str]]:
    """(all checks pass, the checks that failed, as text)."""
    failed = [repr(c) for c in task["expect"] if not check_one(c, w, answer or "")]
    return not failed, failed


def days_from_now(n: int) -> str:
    return (date.fromisoformat(NOW["date"]) + timedelta(days=n)).isoformat()
