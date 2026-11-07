"""The ambiguity gate: a write may not pick one of several matches on its own.

Eval 010, qwen3.5:4b with the strong harness: what is left is mostly acting
when it should ask. "Manda um email pra Ana": find_contact("Ana") returned
Ana Souza and Ana Paula Ribeiro, and the model emailed the first (3/3 runs).
"Cancela a reunião com o fornecedor": search_events returned two supplier
meetings, and it deleted both (3/3). Telling it to ask (eval 010 v5) did not
change that; this gate makes the write fail instead.

A tool marks its `targets` (args that name an existing thing: an address, an
event or task id) and a lookup marks its list results as `candidates`
(find_contact, search_events, list_events, list_tasks...). For a write, the
gate takes the latest candidate list holding the target, and the items of it
the request is about (sharing a word, a number or a date phrase with it).
The write is refused when the target is one of two or more such items,
unless
- the value itself is in the request ("manda pra ana.souza@..."), or
- a narrower lookup returned that item alone, or
- the request names something only that item has among them (a surname, a
  word of the title, its weekday, its date, "amanhã", "semana que vem"), or
- the request points at it by position ("a última", "a primeira", "a
  próxima") and it is that one by date and time, or
- another tool result the request is about pins it: an item sharing a word
  or date with the request that names it and none of the others ("o Bruno
  que vai almoçar comigo na quinta": the lunch event's attendee), or
- the request is plural ("todas", "tudo", "cada", "as aulas", "os eventos").
A target matches an item by one of its own fields (an id, an address), not
by a name inside it: an event whose attendees include "Ana Souza" is not a
match for an email to Ana Souza.
The error lists the matches and says to ask the user which one.

v1 (eval 010 v6) only had the request-word, narrower-lookup and "todas"
rules, over searches only. It asked right in 9/15 runs where it should, and
refused 9 of 21 where context or a plural settled the match.
"""

from __future__ import annotations

import re
import unicodedata
from datetime import date, timedelta
from typing import Any, Iterable, Mapping, Optional

_WEEKDAYS = [("segunda", "monday"), ("terca", "tuesday"), ("quarta", "wednesday"), ("quinta", "thursday"),
             ("sexta", "friday"), ("sabado", "saturday"), ("domingo", "sunday")]
PLURAL = ("todas", "todos", "tudo", "cada", "ambas", "ambos", "as duas", "os dois", "all", "both", "each", "every",
          "everything")
_PLURAL_NP = re.compile(r"\b(?:as|os|das|dos|nas|nos)\s+[a-z]{3,}s\b")
_STOP = {
    "com", "pra", "pro", "que", "uma", "um", "por", "dos", "das", "nos", "nas", "nao", "sim", "the", "and",
    "for", "seu", "sua", "meu", "minha", "mesmo", "agora", "aqui", "para", "pela", "pelo", "como", "mais",
    "isso", "essa", "esse", "este", "esta", "from", "with", "that", "this", "reuni", "meeting", "examp",
    "event", "evento", "nota", "note", "manda", "envia", "email", "favor", "tarefa", "taref", "agend",
    "pode", "tudo", "ele", "ela", "eles", "elas", "dele", "dela", "voce", "you", "your", "tem", "vai",
}
_RELATIVE = {"hoje": 0, "amanha": 1, "depois de amanha": 2, "ontem": -1}
_THIS_WEEK = ("essa semana", "esta semana", "dessa semana", "desta semana", "nessa semana", "nesta semana",
              "this week")
_NEXT_WEEK = ("semana que vem", "proxima semana", "next week")


def norm(s: str) -> str:
    return unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()


def _words(n: str) -> set[str]:
    out = set()
    for w in re.findall(r"[a-z]+", n):
        if len(w) >= 3:
            w = w[:5]
            if w not in _STOP:
                out.add(w)
    out |= set(re.findall(r"\d+", n)) - {"0", "00"}
    return out


def _strings(v: Any) -> Iterable[str]:
    if isinstance(v, dict):
        for x in v.values():
            yield from _strings(x)
    elif isinstance(v, (list, tuple)):
        for x in v:
            yield from _strings(x)
    elif v is not None and not isinstance(v, bool):
        yield str(v)


def _items(v: Any) -> Iterable[Any]:
    """Every dict inside a value (a record, or the records of a list)."""
    if isinstance(v, dict):
        yield v
        for x in v.values():
            if isinstance(x, (dict, list)):
                yield from _items(x)
    elif isinstance(v, list):
        for x in v:
            yield from _items(x)


def _label(item: Any) -> str:
    if not isinstance(item, Mapping):
        return str(item)
    head = item.get("name") or item.get("title") or item.get("id") or ""
    extra = " ".join(str(item[k]) for k in ("date", "start", "due", "email") if item.get(k))
    return f"{head} ({extra})" if extra else str(head)


def _when(item: Any) -> str:
    if not isinstance(item, Mapping):
        return ""
    return f"{item.get('date') or item.get('due') or ''} {item.get('start') or ''}"


class AmbiguityGate:
    def __init__(self, request: str, today: Optional[date] = None, plural: Iterable[str] = PLURAL):
        self.request = norm(request)
        self.today = today
        self.req = _words(self.request) | self._phrases_in(self.request)
        self.plural = (any(re.search(rf"\b{re.escape(p)}\b", self.request) for p in plural)
                       or bool(_PLURAL_NP.search(self.request)))
        self.seen: list[tuple[Any, bool]] = []          # (value, is a candidate list)

    # -- tokens ------------------------------------------------------------------
    def _phrases_in(self, n: str) -> set[str]:
        out = {f"wd:{pt}" for pt, en in _WEEKDAYS if re.search(rf"\b({pt}|{en})", n)}
        out |= {f"dm:{int(d)}/{int(m)}" for d, m in re.findall(r"\b(\d{1,2})/(\d{1,2})\b", n)}
        out |= {f"d:{int(d)}" for d in re.findall(r"\bdia (\d{1,2})\b", n)}
        out |= {f"rel:{k}" for k in _RELATIVE if re.search(rf"\b{k}\b", n)}
        if "rel:depois de amanha" in out:
            out.discard("rel:amanha")
        if any(p in n for p in _THIS_WEEK):
            out.add("wk:this")
        if any(p in n for p in _NEXT_WEEK):
            out.add("wk:next")
        return out

    def _date_phrases(self, s: str) -> set[str]:
        try:
            d = date.fromisoformat(s.strip()[:10]) if re.fullmatch(r"\d{4}-\d{2}-\d{2}", s.strip()[:10]) else None
        except ValueError:
            d = None
        if d is None:
            return set()
        out = {f"wd:{_WEEKDAYS[d.weekday()][0]}", f"dm:{d.day}/{d.month}", f"d:{d.day}"}
        if self.today is not None:
            for k, off in _RELATIVE.items():
                if d == self.today + timedelta(days=off):
                    out.add(f"rel:{k}")
            monday = self.today - timedelta(days=self.today.weekday())
            if monday <= d < monday + timedelta(days=7):
                out.add("wk:this")
            elif monday + timedelta(days=7) <= d < monday + timedelta(days=14):
                out.add("wk:next")
        return out

    def tokens(self, item: Any) -> set[str]:
        out: set[str] = set()
        for s in _strings(item):
            out |= _words(norm(s)) | self._date_phrases(s)
        return out

    # -- the gate ----------------------------------------------------------------
    def observe(self, tool: Any, args: Mapping[str, Any], ok: bool, value: Any) -> None:
        if ok:
            self.seen.append((value, bool(getattr(tool, "candidates", False)) and isinstance(value, list)))

    @staticmethod
    def _holds(item: Any, v: str) -> bool:
        if isinstance(item, Mapping):
            return any(norm(x).strip() == v for x in item.values() if isinstance(x, (str, int)) and not isinstance(x, bool))
        return norm(item).strip() == v if isinstance(item, (str, int)) else False

    def _settled(self, chosen: Any, items: list[Any]) -> bool:
        about = [i for i in items if self.tokens(i) & self.req]
        if not any(i is chosen for i in about) or len(about) <= 1:
            return True                                  # the request is not about several of them
        others = [i for i in about if i is not chosen]
        tc = self.tokens(chosen)
        to = [self.tokens(o) for o in others]
        if (tc & self.req) - set().union(*to):
            return True                                  # the request names something only it has
        order = sorted(about, key=_when)
        if _when(chosen).strip() and len({_when(i) for i in about}) == len(about):
            if re.search(r"\bultim|\blast\b", self.request) and order[-1] is chosen:
                return True
            if re.search(r"\bprimeir|\bproxim|\bfirst\b|\bnext\b(?! week)", self.request) and order[0] is chosen:
                return True
        common = tc.intersection(*to)
        own = tc - set().union(*to)
        others_own = [t - tc for t in to]
        for value, _ in self.seen:                       # another result the request is about pins it
            for ev in _items(value):
                if any(ev is i for i in items) or self._holds_any(ev, items):
                    continue
                te = self.tokens(ev)
                if (te & self.req) - common and te & own and not any(te & oo for oo in others_own):
                    return True
        return False

    def _holds_any(self, ev: Any, items: list[Any]) -> bool:
        return any(isinstance(i, Mapping) and isinstance(ev, Mapping) and i.get("id") is not None
                   and i.get("id") == ev.get("id") for i in items) or any(ev == i for i in items)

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
                lists = [items for items, cand in self.seen if cand and any(self._holds(i, v) for i in items)]
                if not lists or any(len(items) == 1 for items in lists):
                    continue
                items = lists[-1]
                chosen = next(i for i in items if self._holds(i, v))
                if self._settled(chosen, items):
                    continue
                about = [i for i in items if self.tokens(i) & self.req]
                return (f"not done: `{arg}` = {value!r} is one of {len(about)} matches for this request: "
                        + "; ".join(_label(i) for i in about)
                        + ". The request does not say which one. Ask the user which one they mean; "
                          "do not pick one, and do not do it for all of them.")
        return None
