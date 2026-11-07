"""Tool registry: native specs, argument checks, failures as results."""

from __future__ import annotations

import pytest

from harness.tools import Tool, ToolRegistry, calculator_tool, check_args

SCHEMA = {"type": "object",
          "properties": {"path": {"type": "string"}, "n": {"type": "integer"},
                         "mode": {"type": "string", "enum": ["r", "w"]}},
          "required": ["path"]}


def test_check_args_reports_every_problem():
    errs = check_args(SCHEMA, {"n": True, "mode": "x", "extra": 1})
    assert any("missing required argument `path`" in e for e in errs)
    assert any("`n` must be integer" in e for e in errs)          # bool is not an integer
    assert any("`mode` must be one of" in e for e in errs)
    assert any("unknown argument `extra`" in e for e in errs)


def test_check_args_accepts_valid_and_rejects_non_object():
    assert check_args(SCHEMA, {"path": "a.txt", "n": 3, "mode": "r"}) == []
    assert check_args(SCHEMA, ["a.txt"]) == ["arguments must be an object, got list"]


def test_registry_specs_are_native_function_specs():
    reg = ToolRegistry()
    reg.register(calculator_tool({"mu_earth": 3.986e14}))
    (spec,) = reg.specs()
    assert spec["type"] == "function"
    assert spec["function"]["name"] == "calc"
    assert "mu_earth" in spec["function"]["description"]
    assert spec["function"]["parameters"]["required"] == ["expr"]


def test_call_never_raises():
    reg = ToolRegistry()
    reg.register(calculator_tool())

    @reg.tool("boom", "always fails", {"type": "object", "properties": {}})
    def boom():
        raise RuntimeError("disk on fire")

    assert reg.call("calc", {"expr": "2 + 2"}).value == 4.0
    assert reg.call("calc", {"expr": "1/0"}).error == "division by zero"
    assert "missing required argument" in reg.call("calc", {}).error
    assert "unknown tool `nope`" in reg.call("nope", {}).error
    assert reg.call("boom", {}).error == "RuntimeError: disk on fire"


def test_tool_message_shape():
    reg = ToolRegistry()
    reg.register(calculator_tool())
    assert reg.call("calc", {"expr": "1/3"}).to_message() == {
        "role": "tool", "tool_name": "calc", "content": "0.3333333333"}
    assert reg.call("calc", {"expr": "x"}).to_message()["content"] == "ERROR: unknown name: x"


def test_register_rejects_duplicates_and_non_object_schemas():
    reg = ToolRegistry()
    reg.register(calculator_tool())
    with pytest.raises(ValueError):
        reg.register(calculator_tool())
    with pytest.raises(ValueError):
        reg.register(Tool("t", "d", {"type": "string"}, lambda: None))


def test_grounding_ignores_punctuation_a_tool_format_adds():
    from harness.grounding import Grounding
    g = Grounding.from_texts(["my order is W5442520, thanks"])
    assert g.check(("order_id",), {"order_id": "#W5442520"}) is None
    assert g.check(("order_id",), {"order_id": "#W5442521"}) is not None
