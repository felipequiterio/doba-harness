"""Units → SI, deterministically, so the model never converts.

Eval 009 (harness run 2026-11-05): with thinking off and no pre-extracted
inputs, the 4B wrote "400 km" into an expression as `400` or `40000`. The fix
is to split the work: the model copies each number *with the unit it was
written in*, and this module converts it.

`parse_unit("km^3/s^2")` → `Unit(factor=1e9, dims={"m": 3, "s": -2})`.
Grammar: factors separated by `*`, `·`, spaces or `/` (each `/` divides the
next factor only, so `m/s/s` is m·s⁻²); each factor is a known unit with an
optional exponent (`s^2`, `s2`, `s**-1`). Angles carry a `rad` dimension so
an angle input is named `_rad` and is never confused with a pure number.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

_M, _S, _KG, _RAD = "m", "s", "kg", "rad"
DIM_ORDER = (_KG, _M, _S, _RAD)

# symbol -> (factor to SI, dims)
_BASE: dict[str, tuple[float, dict[str, int]]] = {
    "m": (1.0, {_M: 1}), "km": (1e3, {_M: 1}), "cm": (1e-2, {_M: 1}), "mm": (1e-3, {_M: 1}),
    "au": (1.495978707e11, {_M: 1}),
    "s": (1.0, {_S: 1}), "min": (60.0, {_S: 1}), "h": (3600.0, {_S: 1}),
    "day": (86400.0, {_S: 1}), "yr": (365.25 * 86400.0, {_S: 1}),
    "kg": (1.0, {_KG: 1}), "g": (1e-3, {_KG: 1}), "t": (1e3, {_KG: 1}),
    "rad": (1.0, {_RAD: 1}), "deg": (math.pi / 180.0, {_RAD: 1}),
    "N": (1.0, {_KG: 1, _M: 1, _S: -2}), "kN": (1e3, {_KG: 1, _M: 1, _S: -2}),
    "J": (1.0, {_KG: 1, _M: 2, _S: -2}), "kJ": (1e3, {_KG: 1, _M: 2, _S: -2}),
    "W": (1.0, {_KG: 1, _M: 2, _S: -3}), "kW": (1e3, {_KG: 1, _M: 2, _S: -3}),
    "Hz": (1.0, {_S: -1}),
}
_ALIASES: dict[str, str] = {
    "meter": "m", "meters": "m", "metre": "m", "metres": "m",
    "kilometer": "km", "kilometers": "km", "kilometre": "km", "kilometres": "km",
    "centimeter": "cm", "centimeters": "cm", "millimeter": "mm", "millimeters": "mm",
    "sec": "s", "secs": "s", "second": "s", "seconds": "s",
    "mins": "min", "minute": "min", "minutes": "min",
    "hr": "h", "hrs": "h", "hour": "h", "hours": "h",
    "d": "day", "days": "day", "yrs": "yr", "year": "yr", "years": "yr",
    "kilogram": "kg", "kilograms": "kg", "gram": "g", "grams": "g",
    "ton": "t", "tons": "t", "tonne": "t", "tonnes": "t",
    "radian": "rad", "radians": "rad", "degree": "deg", "degrees": "deg", "°": "deg",
    "newton": "N", "newtons": "N", "joule": "J", "joules": "J", "watt": "W", "watts": "W",
}
_DIMENSIONLESS = {"", "1", "-", "none", "dimensionless", "unitless", "count"}
_FACTOR_RE = re.compile(r"^([A-Za-z°µ]+)(?:\^?(-?\d+))?$")


class UnitError(ValueError):
    pass


@dataclass(frozen=True)
class Unit:
    factor: float
    dims: dict[str, int] = field(default_factory=dict)

    def si(self) -> str:
        """SI unit as text, e.g. 'm^3/s^2'; '' for a pure number."""
        num = [_fmt(d, p) for d, p in self._ordered() if p > 0]
        den = [_fmt(d, -p) for d, p in self._ordered() if p < 0]
        if not num and not den:
            return ""
        return ("*".join(num) or "1") + ("/" + "/".join(den) if den else "")

    def suffix(self) -> str:
        """Name suffix for an SI value, e.g. 'm3_per_s2'; '' for a pure number."""
        num = "".join(f"{d}{p if p != 1 else ''}" for d, p in self._ordered() if p > 0)
        den = "".join(f"{d}{-p if p != -1 else ''}" for d, p in self._ordered() if p < 0)
        return num + (f"_per_{den}" if den else "") if (num or den) else ""

    def _ordered(self) -> list[tuple[str, int]]:
        return [(d, self.dims[d]) for d in DIM_ORDER if self.dims.get(d)]


def _fmt(d: str, p: int) -> str:
    return d if p == 1 else f"{d}^{p}"


def _lookup(sym: str) -> tuple[float, dict[str, int]]:
    for cand in (sym, _ALIASES.get(sym), sym.lower(), _ALIASES.get(sym.lower())):
        if cand and cand in _BASE:
            return _BASE[cand]
    raise UnitError(f"unknown unit `{sym}`")


def parse_unit(text: str) -> Unit:
    t = (text or "").strip().replace("**", "^").replace("·", "*")
    if t.lower() in _DIMENSIONLESS:
        return Unit(1.0, {})
    if t in ("%", "percent"):
        return Unit(0.01, {})
    t = re.sub(r"\s*([*/^])\s*", r"\1", t)          # "km / s" -> "km/s"
    tokens = re.findall(r"[*/]|[^*/\s]+", t)
    factor, dims, sign = 1.0, {}, 1
    expect_factor = True
    for tok in tokens:
        if tok in "*/":
            if expect_factor:
                raise UnitError(f"cannot read unit `{text}`")
            sign = -1 if tok == "/" else 1
            expect_factor = True
            continue
        m = _FACTOR_RE.match(tok)
        if not m:
            raise UnitError(f"cannot read unit `{text}`")
        f, d = _lookup(m.group(1))
        p = int(m.group(2) or 1) * sign
        factor *= f ** p
        for k, v in d.items():
            dims[k] = dims.get(k, 0) + v * p
        sign, expect_factor = 1, False
    if expect_factor:
        raise UnitError(f"cannot read unit `{text}`")
    return Unit(factor, {k: v for k, v in dims.items() if v})


_SEP = ",    "
_NUM_RE = re.compile(
    r"\d(?:[\d.%s]*\d)?" % _SEP
    + r"(?:\s*[eE]([-+]?\d+)|\s*[×x*·]\s*10\s*(?:\^|\*\*)\s*([-−+]?\d+))?")


def numbers_in(text: str) -> list[float]:
    """Every number written in `text`. Digit groups split by a space, thin space
    or comma are read both joined ("35 786" → 35786) and apart (35, 786), and
    scientific notation is read in both forms: 3.986e14, 1.495 978 707 × 10^11."""
    out: list[float] = []
    for m in _NUM_RE.finditer(text or ""):
        exp = (m.group(1) or m.group(2) or "").replace("−", "-")
        raw = m.group(0)
        mant = raw[:m.start(1) - m.start(0)] if m.group(1) else (
            raw[:m.start(2) - m.start(0)] if m.group(2) else raw)
        mant = re.sub(r"\s*[eE×x*·]\s*(10\s*(\^|\*\*)\s*)?$", "", mant.strip())
        joined = re.sub("[%s]" % _SEP, "", mant)
        cands = {joined, *re.split("[%s]+" % _SEP, mant)}
        if exp:
            cands.add(f"{joined}e{exp}")
        for cand in cands:
            try:
                out.append(float(cand))
            except ValueError:
                pass
    return out
