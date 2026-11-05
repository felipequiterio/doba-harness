"""The calculator: static analysis, safe evaluation, errors a model can act on."""

from __future__ import annotations

import math

import pytest

from harness.calculator import CalcError, evaluate, parse


def test_parse_collects_names_and_calls_separately():
    p = parse("sqrt(mu / r1) + max(a, 2*b)")
    assert p.names == {"mu", "r1", "a", "b"}
    assert p.calls == {"sqrt", "max"}


def test_caret_is_power():
    assert evaluate("2^10", {}) == 1024.0


def test_evaluates_against_env_and_math_constants():
    assert evaluate("2 * pi * r", {"r": 1.0}) == pytest.approx(2 * math.pi)


@pytest.mark.parametrize("expr", [
    "__import__('os')", "a.b", "x[0]", "lambda: 1", "(y := 2)", "f(x=1)", "1; 2",
    "'text'", "True", "1, 2", "[1, 2]", "1 if x else 2", "a < b",
])
def test_rejects_unsafe_or_non_arithmetic(expr):
    with pytest.raises(CalcError):
        evaluate(expr, {"x": 1.0, "a": 1.0, "b": 2.0})


def test_unknown_function_is_reported_by_name():
    with pytest.raises(CalcError, match="unknown function: foo"):
        evaluate("foo(1)", {})


@pytest.mark.parametrize("expr, msg", [
    ("1 / 0", "division by zero"),
    ("sqrt(-1)", "math domain"),
    ("acos(2)", "math domain"),
    ("(-8) ** (1/3)", "math domain"),
    ("9 ** 9 ** 9", "overflow"),
    ("1e308 * 10", "not finite"),
])
def test_math_failures_become_actionable_errors(expr, msg):
    with pytest.raises(CalcError, match=msg):
        evaluate(expr, {})


def test_result_is_always_float():
    v = evaluate("floor(2.7)", {})
    assert v == 2.0 and isinstance(v, float)
