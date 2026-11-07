"""Tool calls a model wrote as text, recovered as structured calls.

Eval 010, llama3.1:8b: in 50-88 of 270 runs the model ended with a tool
call in its answer (`{"name": "get_weather", "parameters": {...}}`) that
Ollama's template did not parse, so the loop took the JSON as the final
answer. phi4-mini did the same with `[{"type": "create_event", "title": ...}]`.

`parse_text_calls` finds JSON objects in a reply's text and keeps the ones
that name a registered tool. It accepts the shapes small models write:
- {"name": T, "parameters" | "arguments": {...}}  (arguments may be a JSON string)
- {"function": {"name": T, "arguments": {...}}}   (OpenAI style)
- {"type": T, ...flat arguments}                   (phi4-mini)
- a list of any of these.
A tool's own spec echoed back ({"type": "function", ...} or arguments that
look like a JSON schema) is not a call. Anything else is left as text, so
an answer that quotes a JSON record ({"name": "Ana", ...}) stays an answer.

A call to a tool that does not exist, in the exact call shape (only the keys
"name" and "parameters" / "arguments"), is kept: the registry answers it
with "unknown tool; available: ...", which the model can act on. llama3.1:8b
wrote 30 of its 81 text calls to invented tools (`get_exchange_rate`, `cat`).
"""

from __future__ import annotations

import json
import re
from typing import Any, Iterable, Optional

from .model import ToolCall

_START = re.compile(r"[\[{]")


def _json_values(text: str) -> list[tuple[int, int, Any]]:
    """(start, end, value) of each top-level JSON object or array in `text`."""
    dec = json.JSONDecoder()
    out: list[tuple[int, int, Any]] = []
    i = 0
    while True:
        m = _START.search(text, i)
        if not m:
            return out
        try:
            v, end = dec.raw_decode(text, m.start())
        except ValueError:
            i = m.start() + 1
            continue
        out.append((m.start(), end, v))
        i = end


def _is_schema(args: Any) -> bool:
    return isinstance(args, dict) and args.get("type") == "object" and "properties" in args


def _one(v: Any, names: set[str]) -> Optional[ToolCall]:
    if not isinstance(v, dict):
        return None
    if isinstance(v.get("function"), dict) and "name" in v["function"]:      # OpenAI style
        v = v["function"]
    name = v.get("name")
    call_shape = set(v) in ({"name", "parameters"}, {"name", "arguments"})
    if isinstance(name, str) and (name in names or (call_shape and re.fullmatch(r"[A-Za-z_][\w.]*", name))):
        args = v.get("parameters", v.get("arguments", {}))
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                return None
        if not isinstance(args, dict) or _is_schema(args):
            return None
        return ToolCall(name=name, arguments=args)
    t = v.get("type")
    if isinstance(t, str) and t in names:                                    # flat: {"type": T, ...}
        args = {k: x for k, x in v.items() if k != "type"}
        if "description" in args and _is_schema(args.get("parameters")):    # an echoed spec
            return None
        return ToolCall(name=t, arguments=args)
    return None


def parse_text_calls(text: str, tool_names: Iterable[str]) -> tuple[list[ToolCall], str]:
    """(calls, text with the call JSON removed). No calls -> ([], text)."""
    names = set(tool_names)
    calls: list[ToolCall] = []
    spans: list[tuple[int, int]] = []
    for start, end, v in _json_values(text or ""):
        items = v if isinstance(v, list) else [v]
        found = [c for c in (_one(x, names) for x in items) if c is not None]
        if found and len(found) == len(items):
            calls += found
            spans.append((start, end))
    if not calls:
        return [], text
    rest, last = [], 0
    for s, e in spans:
        rest.append(text[last:s])
        last = e
    rest.append(text[last:])
    rest_text = re.sub(r"```(?:json)?\s*```", "", "".join(rest)).strip()
    return calls, rest_text
