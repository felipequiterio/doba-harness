"""Formula cards: find the ones a task needs.

A card is a dict: {"name", "equation", "variables": {symbol: description},
"when"}. Variable descriptions carry their unit in brackets ("circular speed
at r_1 [m/s]"); the first symbol on the equation's left side is what the card
computes.

Eval 009 (harness run 2026-11-05): with thinking off, the 4B solves 14/15
with the right cards and 9/15 with BM25's top 5. BM25 on the problem
statement finds the card named after the maneuver (`hohmann-total-dv`) but
misses the ones it is built from (`vis-viva`, `circular-orbit-speed`): the
statement never says "speed". Two ways to close that gap, both here:

- `CardLibrary.retrieve`, deterministic: BM25 seeds, then a hop along
  dependencies. Each seed's input variables (`v_c1 = circular speed at r_1
  [m/s]`) are looked up among the cards that *compute* something in that unit,
  so a card needing a speed pulls in a card that gives one.
- `select_cards`, one model call: the model sees a compact catalogue (name,
  equation, when) and picks names. The JSON schema puts the names in an
  `enum`, so it cannot invent a card. A library bigger than `shortlist`
  is cut down by `retrieve` first.

Cards with the same equation (whitespace aside) are kept once, so the k
slots are not spent on duplicates; the dropped names stay as aliases
(listed in the catalogue, accepted in a selection).
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional

from .model import Model
from .trace import Trace

Card = dict[str, Any]

_TOKEN_RE = re.compile(r"[a-z][a-z0-9]*")
_STOP = frozenset("""
a an the of to in on at for from by with and or is are be as it its this that
what which compute find give your you m s km rad deg degrees value answer
""".split())
_ID_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_UNIT_RE = re.compile(r"\[([^\]]*)\]")
_FUNCS = frozenset("sqrt cos sin tan abs asin acos atan atan2 ln log log10 exp min max pi".split())


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens; splits snake/kebab case (`vis-viva`, `v_c`)."""
    text = text.lower().replace("_", " ").replace("-", " ")
    return [t for t in _TOKEN_RE.findall(text) if t not in _STOP and len(t) > 1]


def equation_key(card: Card) -> str:
    """The equation without whitespace; after a `⇒`, only its last form."""
    return re.sub(r"\s+", "", str(card.get("equation", "")).split("⇒")[-1])


def output_symbol(card: Card) -> Optional[str]:
    """The symbol the card computes: the last name on the left of `=` in the
    equation's final form (`tan(E/2) = ... ⇒ E = ...` → `E`)."""
    lhs = str(card.get("equation", "")).split("⇒")[-1].split("=")[0]
    names = [n for n in _ID_RE.findall(lhs) if n not in _FUNCS]
    return names[-1] if names else None


def unit_of(description: str) -> Optional[str]:
    m = _UNIT_RE.search(description or "")
    return m.group(1).replace(" ", "") if m else None


def output_unit(card: Card) -> Optional[str]:
    return unit_of((card.get("variables") or {}).get(output_symbol(card) or "", ""))


def card_text(card: Card) -> str:
    parts = [card.get("name", ""), card.get("equation", ""), card.get("when", "")]
    parts += [f"{k} {v}" for k, v in (card.get("variables") or {}).items()]
    return " ".join(str(p) for p in parts)


def _producer_text(card: Card) -> str:
    """What a card offers: its name, what it computes, when it applies."""
    out = output_symbol(card) or ""
    return " ".join([str(card.get("name", "")), (card.get("variables") or {}).get(out, ""),
                     str(card.get("when", ""))])


class BM25:
    """Okapi BM25 over fixed documents (token lists)."""

    def __init__(self, docs: list[list[str]], *, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(d) for d in docs]
        self.lens = [len(d) for d in docs]
        n = len(docs)
        self.avgdl = (sum(self.lens) / n) if n else 0.0
        df = Counter(t for d in docs for t in set(d))
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: str) -> list[float]:
        q = tokenize(query)
        out = []
        for tf, dl in zip(self.tf, self.lens):
            norm = self.k1 * (1 - self.b + self.b * dl / self.avgdl) if self.avgdl else self.k1
            out.append(sum(self.idf[t] * tf[t] * (self.k1 + 1) / (tf[t] + norm) for t in q if t in tf))
        return out


class CardLibrary:
    def __init__(self, cards: Iterable[Card]):
        kept: dict[str, Card] = {}
        self.cards: list[Card] = []
        self.aliases: dict[str, list[str]] = {}          # kept name -> dropped names
        self.by_name: dict[str, Card] = {}               # every name, aliases included
        for c in cards:
            key = equation_key(c)
            if key in kept:
                first = kept[key]
                if c["name"] != first["name"] and c["name"] not in self.by_name:
                    self.aliases.setdefault(first["name"], []).append(c["name"])
                    self.by_name[c["name"]] = first
                continue
            kept[key] = c
            self.cards.append(c)
            self.by_name.setdefault(c["name"], c)
        self._index = BM25([tokenize(card_text(c)) for c in self.cards])
        self._producers = BM25([tokenize(_producer_text(c)) for c in self.cards])

    def __len__(self) -> int:
        return len(self.cards)

    def _ranked(self, scores: list[float]) -> list[int]:
        """Best first; ties break by name, so results are deterministic."""
        return sorted(range(len(self.cards)), key=lambda i: (-scores[i], self.cards[i]["name"]))

    def search(self, query: str, k: int) -> list[Card]:
        return [self.cards[i] for i in self._ranked(self._index.scores(query))[:k]]

    def producer(self, symbol: str, description: str, *, exclude: str = "") -> Optional[Card]:
        """The card that best computes the quantity `description` describes:
        among cards whose output has the same unit (when both are known), the
        best BM25 match on what they compute."""
        unit = unit_of(description)
        scores = self._producers.scores(f"{description} {symbol.replace('_', ' ')}")
        for i in self._ranked(scores):
            c = self.cards[i]
            if scores[i] <= 0:
                return None
            if c["name"] == exclude:
                continue
            ou = output_unit(c)
            if unit and ou and ou != unit:
                continue
            return c
        return None

    def expand(self, cards: list[Card], k: int) -> list[Card]:
        """Add the cards that compute the inputs of `cards`, breadth first,
        until there are k. A need whose best producer is already in the set
        counts as met."""
        out = list(cards)
        names = {c["name"] for c in out}
        frontier = list(out)
        while frontier and len(out) < k:
            card = frontier.pop(0)
            out_sym = output_symbol(card)
            for sym, desc in (card.get("variables") or {}).items():
                if len(out) >= k:
                    break
                if sym == out_sym:
                    continue
                p = self.producer(sym, str(desc), exclude=card["name"])
                if p is None or p["name"] in names:
                    continue
                names.add(p["name"])
                out.append(p)
                frontier.append(p)
        return out

    def retrieve(self, query: str, k: int, *, seeds: int = 3) -> list[Card]:
        """`seeds` BM25 hits, their dependencies, then more BM25 hits up to k."""
        out = self.expand(self.search(query, min(seeds, k)), k)
        names = {c["name"] for c in out}
        for c in self.search(query, len(self.cards)):
            if len(out) >= k:
                break
            if c["name"] not in names:
                names.add(c["name"])
                out.append(c)
        return out


# --- model selection ---------------------------------------------------------

SELECT_SYSTEM = ("You pick formulas from a library for a problem. You do not solve the "
                 "problem. You only pick names that are in the library.")


def catalogue(cards: Iterable[Card], *, aliases: Optional[dict[str, list[str]]] = None,
              when_chars: int = 120) -> str:
    lines = []
    for c in cards:
        when = str(c.get("when") or "")
        when = when if len(when) <= when_chars else when[:when_chars].rstrip() + "…"
        also = (aliases or {}).get(c["name"])
        name = c["name"] + (f" (also: {', '.join(also)})" if also else "")
        lines.append(f"- {name}: {c.get('equation', '')}" + (f"  ({when})" if when else ""))
    return "\n".join(lines)


def select_schema(names: list[str]) -> dict[str, Any]:
    return {"type": "object",
            "properties": {"cards": {"type": "array", "items": {"type": "string", "enum": names}}},
            "required": ["cards"], "additionalProperties": False}


def select_prompt(task: str, cards: list[Card], k: int,
                  aliases: Optional[dict[str, list[str]]] = None) -> str:
    return (f"PROBLEM:\n{task.strip()}\n\n"
            f"FORMULA LIBRARY:\n{catalogue(cards, aliases=aliases)}\n\n"
            f"Pick the formulas needed to solve the problem, at most {k}, most important first. "
            "Include the formulas for the intermediate quantities the others use "
            "(a formula that needs a speed or a radius needs the formula that gives it). "
            "Leave out formulas for other situations.\n\n"
            'Reply with JSON only: {"cards": ["name", ...]}')


@dataclass
class Selection:
    cards: list[Card] = field(default_factory=list)
    picked: list[str] = field(default_factory=list)      # names as the model returned them
    shortlist: list[str] = field(default_factory=list)   # names the model chose from
    fallback: bool = False                                # cards came from `retrieve`, not the model
    added: list[str] = field(default_factory=list)        # names `expand` added to the model's pick
    error: Optional[str] = None


def select_cards(model: Model, task: str, library: CardLibrary, *, k: int = 5,
                 shortlist: int = 40, think: Optional[bool] = False, max_tokens: int = 1024,
                 temperature: float = 0.2, structured: bool = True, expand: bool = False,
                 trace: Optional[Trace] = None) -> Selection:
    """Up to k cards the model picks for `task`. On a model error, a reply
    that isn't JSON, or an empty pick, falls back to `library.retrieve`.
    With `expand`, free slots go to the cards that compute the picked cards'
    inputs (`CardLibrary.expand`): the model picks, the harness closes the
    dependencies (eval 009: picking `bi-elliptic-total-dv` without `vis-viva`)."""
    trace = trace or Trace()
    pool = (library.cards if len(library) <= shortlist
            else library.retrieve(task, shortlist))
    names = [c["name"] for c in pool]
    accepted = names + [a for n in names for a in library.aliases.get(n, [])]
    sel = Selection(shortlist=names)
    messages = [{"role": "system", "content": SELECT_SYSTEM},
                {"role": "user", "content": select_prompt(task, pool, k, library.aliases)}]
    try:
        reply = model.chat(messages, format=select_schema(accepted) if structured else None,
                           think=think, max_tokens=max_tokens, temperature=temperature)
    except Exception as e:
        trace.event("model_error", role="select", error=repr(e))
        sel.error = repr(e)
    else:
        trace.add_call("select", reply, messages=messages, think=think,
                       num_ctx=getattr(model, "num_ctx", None))
        try:
            data = json.loads(reply.content or "")
        except json.JSONDecodeError:
            data = None
        picked = data.get("cards") if isinstance(data, dict) else None
        if isinstance(picked, list):
            sel.picked = [str(n) for n in picked]
            in_pool = {c["name"] for c in pool}
            for n in sel.picked:
                c = library.by_name.get(n)
                c = c if c is not None and c["name"] in in_pool else None
                if c is not None and c not in sel.cards and len(sel.cards) < k:
                    sel.cards.append(c)
        elif reply.truncated:
            sel.error = "selection cut off at the token limit"
        else:
            sel.error = "selection reply was not the expected JSON"
    if not sel.cards:
        sel.cards = library.retrieve(task, k)
        sel.fallback = True
    elif expand:
        before = {c["name"] for c in sel.cards}
        sel.cards = library.expand(sel.cards, k)
        sel.added = [c["name"] for c in sel.cards if c["name"] not in before]
    trace.event("selected", cards=[c["name"] for c in sel.cards], picked=sel.picked,
                added=sel.added, fallback=sel.fallback)
    return sel
