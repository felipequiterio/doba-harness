"""Input extraction: the model copies the problem's numbers, the harness converts.

One constrained call returns {"inputs": [{"name", "value", "unit"}]}: each
number exactly as written, with the unit as written. The harness then
- checks the number really appears in the problem text (catches a 400 that
  became 40000, or a value the model made up),
- parses the unit and converts to SI (`harness.units`),
- names the input with its SI unit: `start_altitude` + km → `start_altitude_m`,
  `plane_change` + degrees → `plane_change_rad`,
and sends any problem back for a bounded repair, like `program` does. Entries
still wrong after the last repair are dropped, not guessed: the planner can
still write that number itself.

The planner then sees named SI inputs, the same shape eval 009's `given`
arm had (which the no-given arm lost 5 of 15 runs without).
"""

from __future__ import annotations

import json
import keyword
import math
import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional

from . import calculator, units
from .model import Model
from .trace import Trace

SYSTEM = ("You read a problem and list the numbers it states. You copy each number "
          "exactly as written, with its unit as written. You never compute or convert.")

EXAMPLE = ('{"inputs": [{"name": "orbit_altitude", "value": 400, "unit": "km"}, '
           '{"name": "plane_change", "value": 28.5, "unit": "degrees"}, '
           '{"name": "burn_time", "value": 2.5, "unit": "min"}]}')


def extract_schema() -> dict[str, Any]:
    item = {"type": "object",
            "properties": {"name": {"type": "string"}, "value": {"type": "number"},
                           "unit": {"type": "string"}},
            "required": ["name", "value", "unit"], "additionalProperties": False}
    return {"type": "object", "properties": {"inputs": {"type": "array", "items": item}},
            "required": ["inputs"], "additionalProperties": False}


def extract_prompt(task: str) -> str:
    return (f"PROBLEM:\n{task.strip()}\n\n"
            "List every number the problem states, as JSON.\n"
            "RULES:\n"
            "- name: what the quantity is, in snake_case, WITHOUT the unit.\n"
            "- value: the number exactly as written in the problem (35 786 is 35786). "
            "Do not convert units and do not compute anything.\n"
            "- unit: the unit exactly as the problem writes it (km, m/s, degrees, "
            "km^3/s^2, ...); \"\" for a plain number.\n"
            "- Only numbers written in the problem. Leave out constants you know but "
            "the problem does not state.\n\n"
            f"Example of the format:\n{EXAMPLE}\n\n"
            "Reply with the JSON only.")


@dataclass
class Quantity:
    name: str            # as the model wrote it
    value: float         # as written
    unit: str            # as written
    si_name: str         # name used in the program, with the SI unit suffix
    si_value: float
    si_unit: str

    def note(self) -> str:
        return f"{self.value:g} {self.unit}".strip()


@dataclass
class ExtractAttempt:
    reply: str
    accepted: list[Quantity]
    issues: list[str]


@dataclass
class Extraction:
    quantities: list[Quantity] = field(default_factory=list)
    attempts: list[ExtractAttempt] = field(default_factory=list)
    dropped: list[str] = field(default_factory=list)   # issues left after the last repair
    error: Optional[str] = None                        # model call failed

    @property
    def inputs(self) -> dict[str, float]:
        return {q.si_name: q.si_value for q in self.quantities}

    @property
    def notes(self) -> dict[str, str]:
        return {q.si_name: q.note() for q in self.quantities}

    @property
    def n_repairs(self) -> int:
        return max(0, len(self.attempts) - 1)


def _same_unit(word: str, u: units.Unit) -> bool:
    try:
        w = units.parse_unit(word)
    except units.UnitError:
        return False
    return bool(w.dims) and w.dims == u.dims and math.isclose(w.factor, u.factor)


def _base_name(name: str, u: units.Unit) -> str:
    """snake_case name without a trailing copy of its own unit
    (`altitude_km` written in km -> `altitude`; `burn_t` written in s stays)."""
    n = re.sub(r"[^0-9A-Za-z_]+", "_", name.strip()).strip("_")
    parts = n.split("_")
    while len(parts) > 1 and _same_unit(parts[-1], u):
        parts.pop()
    return "_".join(parts)


def _as_number(v: Any) -> Optional[float]:
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        try:
            return float(re.sub(r"[,\s   ]", "", v))
        except ValueError:
            return None
    return None


def _in_text(value: float, written: Iterable[float]) -> bool:
    return any(math.isclose(abs(value), w, rel_tol=1e-9, abs_tol=1e-12) for w in written)


def check(data: Any, task: str, taken: Iterable[str]) -> tuple[list[Quantity], list[str]]:
    """Accepted quantities and the problems with the rest."""
    if not isinstance(data, dict) or not isinstance(data.get("inputs"), list):
        return [], ['the JSON must be an object with an "inputs" list.']
    taken = set(taken) | set(calculator.FUNCTIONS) | set(calculator.CONSTANTS)
    written = units.numbers_in(task)
    out: list[Quantity] = []
    issues: list[str] = []
    for i, item in enumerate(data["inputs"], 1):
        if not isinstance(item, dict):
            issues.append(f"input {i} must be an object with name, value and unit.")
            continue
        label = f"input {i} `{item.get('name')}`"
        value = _as_number(item.get("value"))
        if value is None or not math.isfinite(value):
            issues.append(f"{label}: value must be a number.")
            continue
        unit_text = str(item.get("unit") or "").strip()
        try:
            u = units.parse_unit(unit_text)
        except units.UnitError as e:
            issues.append(f"{label}: {e}. Write the unit with standard symbols "
                          "(m, km, s, min, h, day, kg, deg, rad, m/s, km^3/s^2, ...).")
            continue
        base = _base_name(str(item.get("name") or ""), u)
        if not base or not base.isidentifier() or keyword.iskeyword(base):
            issues.append(f"{label}: name must be snake_case letters, digits and _.")
            continue
        if not _in_text(value, written):
            issues.append(f"{label}: {value:g} is not a number written in the problem. Copy "
                          "the number exactly as written, with its own unit; do not convert.")
            continue
        sfx = u.suffix()
        si_name = f"{base}_{sfx}" if sfx else base
        if si_name in taken or any(q.si_name == si_name for q in out):
            issues.append(f"{label}: the name `{si_name}` is already used; choose another name.")
            continue
        out.append(Quantity(str(item.get("name")), value, unit_text, si_name,
                            value * u.factor, u.si()))
    return out, issues


def _parse_json(text: str) -> Any:
    t = (text or "").strip()
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        i, j = t.find("{"), t.rfind("}")
        if 0 <= i < j:
            try:
                return json.loads(t[i:j + 1])
            except json.JSONDecodeError:
                pass
    return None


def extract_inputs(model: Model, task: str, *, taken: Iterable[str] = (), max_repairs: int = 1,
                   think: Optional[bool] = False, max_tokens: int = 2048,
                   temperature: float = 0.2, structured: bool = True,
                   trace: Optional[Trace] = None) -> Extraction:
    trace = trace or Trace()
    taken = list(taken)
    base = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": extract_prompt(task)}]
    messages = list(base)
    ex = Extraction()
    for n in range(max_repairs + 1):
        role = "extract" if n == 0 else "extract_repair"
        try:
            reply = model.chat(messages, format=extract_schema() if structured else None,
                               think=think, max_tokens=max_tokens, temperature=temperature)
        except Exception as e:
            trace.event("model_error", role=role, error=repr(e))
            ex.error = repr(e)
            return ex
        trace.add_call(role, reply, messages=messages, think=think,
                       num_ctx=getattr(model, "num_ctx", None))
        if reply.truncated:
            accepted, issues = [], ["your output was cut off at the token limit. List the inputs only."]
        else:
            data = _parse_json(reply.content)
            accepted, issues = (check(data, task, taken) if data is not None
                                else ([], ["your reply was not valid JSON. Reply with the JSON only."]))
        ex.attempts.append(ExtractAttempt(reply.content, accepted, issues))
        # Keep the best set seen so far; a repair that loses inputs doesn't win.
        if len(accepted) >= len(ex.quantities):
            ex.quantities = accepted
            ex.dropped = issues
        if not issues:
            break
        trace.event("extract_rejected", attempt=n + 1, issues=issues)
        messages = list(base)
        if reply.content and not reply.truncated:
            messages.append({"role": "assistant", "content": reply.content[:4000]})
        messages.append({"role": "user", "content":
                         "Your list has problems:\n" + "\n".join(f"- {i}" for i in issues)
                         + "\n\nReply with the corrected COMPLETE list as JSON, in the same format."})
    trace.event("extracted", inputs=ex.notes, dropped=ex.dropped)
    return ex
