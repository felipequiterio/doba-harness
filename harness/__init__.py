"""DOBA harness core: the reusable layer between a small local model and its tools.

- `model`      — Ollama /api/chat client (structured output, native tools,
                 per-call thinking) and a scripted model for tests/stubs.
- `calculator` — safe expression parser/evaluator with static analysis.
- `tools`      — typed tool registry; the calculator is the first tool.
- `program`    — plan → validate → execute → repair → answer.
- `agent`      — native tool-calling loop with round caps.
- `trace`      — per-call tokens/latency/context and harness events.
"""

from .agent import AgentResult, run_agent
from .calculator import CalcError
from .model import OllamaModel, Reply, ScriptedModel, ToolCall
from .program import ProgramConfig, ProgramResult, program_schema, solve_program
from .tools import Tool, ToolRegistry, ToolResult, calculator_tool
from .trace import Trace

__all__ = [
    "AgentResult", "CalcError", "OllamaModel", "ProgramConfig", "ProgramResult", "Reply",
    "ScriptedModel", "Tool", "ToolCall", "ToolRegistry", "ToolResult", "Trace",
    "calculator_tool", "program_schema", "run_agent", "solve_program",
]
