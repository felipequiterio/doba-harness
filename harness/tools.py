"""Typed tools and the registry the model sees.

A `Tool` is a name, a description, a JSON schema for its arguments, and a
Python function. The registry renders native tool specs for the model
(`specs()`), checks a call's arguments against the schema before running it,
and turns every failure into a `ToolResult` the model can read. Nothing a
tool does raises into the loop.

The calculator is the first tool (`calculator_tool`). Assistant tools
(files, calendar, shell, ...) register the same way.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping, Optional

from . import calculator
from .grounding import Grounding

_JSON_TYPES: dict[str, tuple[type, ...]] = {
    "string": (str,), "integer": (int,), "number": (int, float), "boolean": (bool,),
    "array": (list,), "object": (dict,),
}


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]          # JSON schema, type "object"
    fn: Callable[..., Any]
    grounded: tuple[str, ...] = ()      # args whose values must come from the request or a tool result
    # Guidance (010 v4): a note appended to the model's view of a result or an
    # error, saying what to do next; the value itself is unchanged.
    hint: Optional[Callable[[Any], Optional[str]]] = None       # successful value -> note
    recover: Optional[Callable[[str], Optional[str]]] = None    # error message -> how to recover
    # Ambiguity gate (harness.ambiguity): args naming an existing thing, and
    # whether this tool's list result is a set of matches for a query.
    targets: tuple[str, ...] = ()
    candidates: bool = False

    def spec(self) -> dict[str, Any]:
        """Native tool spec (Ollama / OpenAI function-calling shape)."""
        return {"type": "function",
                "function": {"name": self.name, "description": self.description,
                             "parameters": self.parameters}}


@dataclass
class ToolResult:
    name: str
    ok: bool
    value: Any = None
    error: Optional[str] = None
    note: Optional[str] = None          # Tool.hint / Tool.recover, shown to the model only

    def to_message(self) -> dict[str, Any]:
        """The `tool` message fed back to the model."""
        if self.ok:
            v = self.value
            text = (f"{v:.10g}" if isinstance(v, float)
                    else v if isinstance(v, str) else json.dumps(v, default=str))
        else:
            text = f"ERROR: {self.error}"
        if self.note:
            text += f"\nNOTE: {self.note}"
        return {"role": "tool", "tool_name": self.name, "content": text}


def check_args(schema: Mapping[str, Any], args: Any) -> list[str]:
    """Check `args` against a flat object schema: required keys, no unknown
    keys, primitive types, enums. Returns a list of problems (empty = ok)."""
    if not isinstance(args, dict):
        return [f"arguments must be an object, got {type(args).__name__}"]
    props: Mapping[str, Any] = schema.get("properties") or {}
    errs = [f"missing required argument `{k}`" for k in schema.get("required") or [] if k not in args]
    for k, v in args.items():
        if k not in props:
            errs.append(f"unknown argument `{k}`" + (f"; expected one of {sorted(props)}" if props else ""))
            continue
        p = props[k]
        t = p.get("type")
        if t in _JSON_TYPES:
            ok = isinstance(v, _JSON_TYPES[t]) and not (t in ("integer", "number") and isinstance(v, bool))
            if not ok:
                errs.append(f"argument `{k}` must be {t}, got {type(v).__name__}")
                continue
        if "enum" in p and v not in p["enum"]:
            errs.append(f"argument `{k}` must be one of {p['enum']}")
    return errs


@dataclass
class ToolRegistry:
    tools: dict[str, Tool] = field(default_factory=dict)

    def register(self, tool: Tool) -> Tool:
        if tool.name in self.tools:
            raise ValueError(f"tool already registered: {tool.name}")
        if (tool.parameters or {}).get("type") != "object":
            raise ValueError(f"{tool.name}: parameters must be a JSON schema of type object")
        self.tools[tool.name] = tool
        return tool

    def tool(self, name: str, description: str, parameters: dict[str, Any]):
        """Decorator form of `register`."""
        def deco(fn: Callable[..., Any]) -> Callable[..., Any]:
            self.register(Tool(name, description, parameters, fn))
            return fn
        return deco

    @property
    def names(self) -> list[str]:
        return list(self.tools)

    def specs(self, names: Optional[Iterable[str]] = None) -> list[dict[str, Any]]:
        chosen = self.tools.values() if names is None else (self.tools[n] for n in names)
        return [t.spec() for t in chosen]

    def call(self, name: str, args: Any, grounding: Optional[Grounding] = None) -> ToolResult:
        """With `grounding`, a tool's `grounded` args are checked before it runs
        (harness.grounding), and a successful result is added to what was seen."""
        tool = self.tools.get(name)
        if tool is None:
            return ToolResult(name, False, error=f"unknown tool `{name}`; available: {', '.join(self.tools) or 'none'}")
        r = self._call(tool, args, grounding)
        try:
            if r.ok and tool.hint is not None:
                r.note = tool.hint(r.value)
            elif not r.ok and tool.recover is not None:
                r.note = tool.recover(r.error or "")
        except Exception:      # a broken hint never breaks the call
            r.note = None
        return r

    def _call(self, tool: Tool, args: Any, grounding: Optional[Grounding]) -> ToolResult:
        name = tool.name
        errs = check_args(tool.parameters, args)
        if errs:
            return ToolResult(name, False, error="; ".join(errs))
        if grounding is not None and tool.grounded:
            err = grounding.check(tool.grounded, args)
            if err:
                return ToolResult(name, False, error=err)
        try:
            r = ToolResult(name, True, value=tool.fn(**args))
        except calculator.CalcError as e:
            return ToolResult(name, False, error=str(e))
        except Exception as e:
            return ToolResult(name, False, error=f"{type(e).__name__}: {e}")
        if grounding is not None:
            grounding.add(r.value)
        return r


def calculator_tool(constants: Optional[Mapping[str, float]] = None, name: str = "calc") -> Tool:
    """The calculator as a native tool: one expression in, one number out."""
    env = dict(constants or {})
    funcs = ", ".join(calculator.FUNCTIONS)
    desc = ("Evaluate ONE arithmetic expression and return its value. "
            f"Operators + - * / ** ( ). Functions: {funcs}. Constants: pi, e"
            + (f", {', '.join(sorted(env))}" if env else "") + ".")
    return Tool(name=name, description=desc,
                parameters={"type": "object",
                            "properties": {"expr": {"type": "string",
                                                    "description": "e.g. sqrt(mu_earth / 7000000)"}},
                            "required": ["expr"]},
                fn=lambda expr: calculator.evaluate(expr, env))
