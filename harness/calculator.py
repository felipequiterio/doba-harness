"""Safe arithmetic: parse an expression once, check it statically, evaluate it.

Model text never reaches `eval`. An expression is parsed with `ast` and walked
against a whitelist of node types, operators and functions. Parsing also
collects the names and functions an expression uses, so a program can be
validated *before* anything runs (`harness.program`).

Differences from `evals/lib/calculator.py` (the eval-era evaluator):
- static analysis (`parse` → `Parsed.names` / `Parsed.calls`);
- every number is a float and `**` goes through `math.pow`, so `9**9**9`
  overflows at once instead of building a huge integer;
- math failures become `CalcError` with a message a model can act on, and a
  non-finite result (nan, inf) is an error, not a value;
- no tuples: one expression, one number.
"""

from __future__ import annotations

import ast
import math
from dataclasses import dataclass
from typing import Any, Callable, Mapping

CONSTANTS: dict[str, float] = {"pi": math.pi, "e": math.e}

FUNCTIONS: dict[str, Callable[..., Any]] = {
    "sqrt": math.sqrt, "abs": abs, "exp": math.exp, "pow": math.pow,
    "log": math.log, "log10": math.log10, "log2": math.log2,
    "sin": math.sin, "cos": math.cos, "tan": math.tan,
    "asin": math.asin, "acos": math.acos, "atan": math.atan, "atan2": math.atan2,
    "radians": math.radians, "degrees": math.degrees,
    "floor": math.floor, "ceil": math.ceil, "round": round,
    "min": min, "max": max,
}

_BINOPS: dict[type, str] = {
    ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/",
    ast.FloorDiv: "//", ast.Mod: "%", ast.Pow: "**",
}
_FORBIDDEN = ("__", "import ", "lambda", ":=", ";")


class CalcError(Exception):
    """An expression that is invalid, unsafe, or failed to evaluate."""


@dataclass(frozen=True)
class Parsed:
    expr: str
    tree: ast.Expression
    names: frozenset[str]   # variables read (function names excluded)
    calls: frozenset[str]   # functions called


def parse(expr: str) -> Parsed:
    """Parse and statically check `expr`. Raises CalcError."""
    if not isinstance(expr, str) or not expr.strip():
        raise CalcError("empty expression")
    # Models write `r^2` for a power. In these expressions `^` is never xor.
    src = expr.strip().replace("^", "**")
    if any(bad in src for bad in _FORBIDDEN):
        raise CalcError("forbidden construct in expression")
    try:
        tree = ast.parse(src, mode="eval")
    except SyntaxError as e:
        raise CalcError(f"syntax error: {e.msg}") from e
    names: set[str] = set()
    calls: set[str] = set()
    _check(tree.body, names, calls)
    return Parsed(src, tree, frozenset(names), frozenset(calls))


def _check(node: ast.AST, names: set[str], calls: set[str]) -> None:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise CalcError(f"unsupported constant: {node.value!r}")
    elif isinstance(node, ast.Name):
        names.add(node.id)
    elif isinstance(node, ast.BinOp):
        if type(node.op) not in _BINOPS:
            raise CalcError(f"operator not allowed: {type(node.op).__name__}")
        _check(node.left, names, calls)
        _check(node.right, names, calls)
    elif isinstance(node, ast.UnaryOp):
        if not isinstance(node.op, (ast.UAdd, ast.USub)):
            raise CalcError(f"operator not allowed: {type(node.op).__name__}")
        _check(node.operand, names, calls)
    elif isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name):
            raise CalcError("only plain function calls are allowed, like sqrt(x)")
        if node.keywords or any(isinstance(a, ast.Starred) for a in node.args):
            raise CalcError("function arguments must be plain positional values")
        calls.add(node.func.id)
        for a in node.args:
            _check(a, names, calls)
    elif isinstance(node, ast.Tuple):
        raise CalcError("one expression must compute one number (no commas)")
    else:
        raise CalcError(f"not allowed in an expression: {type(node).__name__}")


def evaluate(expr: "str | Parsed", env: Mapping[str, float]) -> float:
    """Evaluate against `env` (+ math constants). Raises CalcError."""
    p = expr if isinstance(expr, Parsed) else parse(expr)
    for f in p.calls:
        if f not in FUNCTIONS:
            raise CalcError(f"unknown function: {f}")
    scope = {**CONSTANTS, **env}
    try:
        value = _eval(p.tree.body, scope)
    except CalcError:
        raise
    except ZeroDivisionError:
        raise CalcError("division by zero") from None
    except OverflowError:
        raise CalcError("overflow: the result is too large") from None
    except ValueError as e:
        raise CalcError(f"math domain error ({e}); e.g. sqrt or log of a negative number, "
                        "acos/asin outside [-1, 1], or a negative number to a fractional power") from None
    except TypeError as e:
        raise CalcError(f"wrong arguments: {e}") from None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CalcError(f"did not evaluate to a number: {value!r}")
    value = float(value)
    if not math.isfinite(value):
        raise CalcError(f"result is not finite: {value}")
    return value


def _eval(node: ast.AST, scope: Mapping[str, float]) -> float:
    if isinstance(node, ast.Constant):
        return float(node.value)
    if isinstance(node, ast.Name):
        if node.id not in scope:
            raise CalcError(f"unknown name: {node.id}")
        return scope[node.id]
    if isinstance(node, ast.UnaryOp):
        v = _eval(node.operand, scope)
        return -v if isinstance(node.op, ast.USub) else +v
    if isinstance(node, ast.Call):
        return FUNCTIONS[node.func.id](*(_eval(a, scope) for a in node.args))
    if isinstance(node, ast.BinOp):
        a, b = _eval(node.left, scope), _eval(node.right, scope)
        op = type(node.op)
        if op is ast.Add: return a + b
        if op is ast.Sub: return a - b
        if op is ast.Mult: return a * b
        if op is ast.Div: return a / b
        if op is ast.FloorDiv: return a // b
        if op is ast.Mod: return a % b
        if op is ast.Pow: return math.pow(a, b)
    raise CalcError(f"not allowed in an expression: {type(node).__name__}")
