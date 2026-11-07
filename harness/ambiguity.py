"""The ambiguity gate: a write may not pick one of several matches on its own.

Eval 010, qwen3.5:4b with the strong harness: what is left is mostly acting
when it should ask. "Manda um email pra Ana": find_contact("Ana") returned
Ana Souza and Ana Paula Ribeiro, and the model emailed the first (3/3 runs).
"Cancela a reunião com o fornecedor": search_events returned two supplier
meetings, and it deleted both (3/3). Telling it to ask (eval 010 v5,
`contact_hint`) did not change that; this gate makes the write fail instead.

A tool marks its `targets` (args that name an existing thing: an address, an
event id) and a search marks its results as `candidates` (find_contact,
search_events: the matches of a query, not a listing of a day). A write is
refused when a target value is one item of a candidate list with more than
one item, unless
- the value itself is in the request ("manda pra ana.souza@..."), or
- a narrower lookup returned that item alone, or
- the request names something only that item has (a surname, a word of the
  title, its weekday or date: "a reunião de quinta", "a Ana Souza"), or
- the request is plural ("todas", "cada", "ambas"...).
The error lists the matches and says to ask the user which one.
"""

from __future__ import annotations

import re
import unicodedata
from datetime import date
from typing import Any, Iterable, Mapping, Optional

_WEEKDAYS = [("segunda", "monday"), ("terca", "tuesday"), ("quarta", "wednesday"), ("quinta", "thursday"),
             ("sexta", "friday"), ("sabado", "saturday"), ("domingo", "sunday")]
PLURAL = ("todas", "todos", "cada", "ambas", "ambos", "as duas", "os dois", "all of", "both", "each", "every")
_STOP = {"para", "pela", "pelo", "como", "mais", "isso", "essa", "esse", "este", "esta", "from", "with",
         "that", "this", "reuniao", "meeting", "example", "evento", "event", "nota", "note"}


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    return s


def _date_words(v: str) -> set[str]:
    try:
        d = date.fromisoformat(v)
    except ValueError:
        return set()
    pt, en = _WEEKDAYS[d.weekday()]
    return {pt, en, f"{d.day:02d}/{d.month:02d}", f"{d.day}/{d.month}", f"dia {d.day}"}


def _strings(v: Any) -> Iterable[str]:
    if isinstance(v, dict):
        for x in v.values():
            yield from _strings(x)
    elif isinstance(v, (list, tuple)):
        for x in v:
            yield from _strings(x)
    elif v is not None and not isinstance(v, bool):
        yield str(v)


def tokens(item: Any) -> set[str]:
    """Words (4+ letters, not stopwords), numbers and date words of an item."""
    out: set[str] = set()
    for s in _strings(item):
        n = norm(s)
        out |= {t for t in re.findall(r"[a-z]+", n) if len(t) >= 4 and t not in _STOP}
        out |= set(re.findall(r"\d+", n)) - {"0", "00"}
        out |= {w for w in _date_words(s.strip())}
    return out


def _request_has(req: str, req_tokens: set[str], tok: str) -> bool:
    return tok in req_tokens if " " not in tok and "/" not in tok else tok in req


def _label(item: Any) -> str:
    if not isinstance(item, Mapping):
        return str(item)
    head = item.get("name") or item.get("title") or item.get("id") or ""
    extra = " ".join(str(item[k]) for k in ("date", "start", "email") if item.get(k))
    return f"{head} ({extra})" if extra else str(head)


class AmbiguityGate:
    def __init__(self, request: str, plural: Iterable[str] = PLURAL):
        self.request = norm(request)
        self.req_tokens = tokens(request) | set(re.findall(r"[a-z]+|\d+", self.request))
        self.plural = any(re.search(rf"\b{re.escape(p)}\b", self.request) for p in plural)
        self.lists: list[tuple[str, dict[str, Any], list[Any]]] = []    # (tool, args, items)

    def observe(self, tool: Any, args: Mapping[str, Any], ok: bool, value: Any) -> None:
        if ok and getattr(tool, "candidates", False) and isinstance(value, list):
            self.lists.append((tool.name, dict(args), list(value)))

    @staticmethod
    def _holds(item: Any, v: str) -> bool:
        return any(norm(s).strip() == v for s in _strings(item))

    def check(self, tool: Any, args: Mapping[str, Any]) -> Optional[str]:
        """None if the write may go, else an error for the model."""
        if self.plural:
            return None
        for arg in getattr(tool, "targets", ()):
            raw = args.get(arg)
            values = [p.strip() for x in ([raw] if isinstance(raw, str) else raw or [])
                      for p in str(x).split(",") if p.strip()]
            for value in values:
                v = norm(value)
                if len(v) >= 4 and v in self.request:
                    continue
                hits = [(n, a, items) for n, a, items in self.lists if any(self._holds(i, v) for i in items)]
                if not hits or any(len(items) == 1 for _, _, items in hits):
                    continue
                name, a, items = hits[-1]
                chosen = next(i for i in items if self._holds(i, v))
                others = set().union(*(tokens(i) for i in items if i is not chosen))
                own = tokens(chosen) - others
                if any(_request_has(self.request, self.req_tokens, t) for t in own):
                    continue
                q = ", ".join(f"{k}={x!r}" for k, x in a.items())
                return (f"not done: `{arg}` = {value!r} is one of {len(items)} matches of {name}({q}): "
                        + "; ".join(_label(i) for i in items)
                        + ". The request does not say which one. Ask the user which one they mean; "
                          "do not pick one, and do not do it for all of them.")
        return None
