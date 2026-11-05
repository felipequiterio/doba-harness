"""
retrieve — lexical (BM25) retrieval of formula cards, stdlib only (eval 009).

Every eval before 009 either handed the model the exactly-right oracle cards
(C3) or none (C2). 006 mixed in hand-picked distractors. This module is the
honest middle: a real retriever, the problem statement as the query, and the
whole dataset's card pool as the corpus. Nothing about the target problem is
used except its statement.

It is *closed-pool* retrieval: the correct cards are in the pool by
construction (they are the dataset's own oracle cards), so retrieval can only
fail by ranking, not by absence. That makes it an upper bound for "RAG over a
formula reference", not a stand-in for open-web retrieval. `recall` is
recorded per run, so a miss is always distinguishable from a mis-use.

    pool = card_pool(problems)
    hits = BM25(pool).top_k(problem["statement"], k=4)
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any, Iterable

_TOKEN_RE = re.compile(r"[a-z][a-z0-9]*")

# Words that carry no signal for picking an astrodynamics formula. Kept short
# on purpose: BM25's IDF already discounts the common ones.
_STOP = frozenset("""
a an the of to in on at for from by with and or is are be as it its this that
what which compute find give your you m s km rad deg degrees value answer
""".split())


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens; splits snake/kebab case (`vis-viva`, `v_c`)."""
    text = text.lower().replace("_", " ").replace("-", " ")
    return [t for t in _TOKEN_RE.findall(text) if t not in _STOP and len(t) > 1]


def card_text(card: dict[str, Any]) -> str:
    parts = [card.get("name", ""), card.get("equation", ""), card.get("when", "")]
    parts += [f"{k} {v}" for k, v in (card.get("variables") or {}).items()]
    return " ".join(str(p) for p in parts)


def card_pool(problems: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Every distinct oracle card in the dataset, de-duplicated by name
    (first occurrence wins), in a deterministic order."""
    seen: dict[str, dict[str, Any]] = {}
    for p in problems:
        for c in p.get("oracle_cards") or []:
            seen.setdefault(c["name"], c)
    return [seen[n] for n in sorted(seen)]


class BM25:
    """Okapi BM25 over a fixed list of cards."""

    def __init__(self, cards: list[dict[str, Any]], *, k1: float = 1.5, b: float = 0.75):
        self.cards = cards
        self.k1, self.b = k1, b
        self.docs = [tokenize(card_text(c)) for c in cards]
        self.tf = [Counter(d) for d in self.docs]
        n = len(self.docs)
        self.avgdl = (sum(len(d) for d in self.docs) / n) if n else 0.0
        df = Counter(t for d in self.docs for t in set(d))
        # BM25+ style non-negative IDF.
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: str) -> list[float]:
        q = tokenize(query)
        out = []
        for tf, d in zip(self.tf, self.docs):
            norm = self.k1 * (1 - self.b + self.b * len(d) / self.avgdl) if self.avgdl else self.k1
            s = 0.0
            for t in q:
                f = tf.get(t, 0)
                if f:
                    s += self.idf[t] * f * (self.k1 + 1) / (f + norm)
            out.append(s)
        return out

    def top_k(self, query: str, k: int) -> list[dict[str, Any]]:
        """The k best cards, best first. Ties break by card name, so the
        result is deterministic."""
        sc = self.scores(query)
        order = sorted(range(len(self.cards)), key=lambda i: (-sc[i], self.cards[i]["name"]))
        return [self.cards[i] for i in order[:k]]


def recall(retrieved: list[dict[str, Any]], oracle: list[dict[str, Any]]) -> float:
    """Fraction of the problem's oracle cards that were retrieved (1.0 if it
    has none)."""
    want = {c["name"] for c in oracle}
    if not want:
        return 1.0
    return len(want & {c["name"] for c in retrieved}) / len(want)
