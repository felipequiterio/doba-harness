"""DOBA harness core: the reusable layer between a small local model and its tools.

- `model`      — Ollama /api/chat client (structured output, native tools,
                 per-call thinking) and a scripted model for tests/stubs.
- `calculator` — safe expression parser/evaluator with static analysis.
- `tools`      — typed tool registry; the calculator is the first tool.
- `units`      — unit parsing and SI conversion.
- `extract`    — input extraction: the model copies numbers + units, the harness converts.
- `knowledge`  — formula cards: BM25 + dependency hop, or model selection.
- `program`    — plan → validate → execute → repair → answer.
- `agent`      — native tool-calling loop with round caps.
- `trace`      — per-call tokens/latency/context and harness events.
"""

from .agent import AgentResult, run_agent
from .calculator import CalcError
from .extract import Extraction, extract_inputs
from .knowledge import CardLibrary, Selection, select_cards
from .model import OllamaModel, Reply, ScriptedModel, ToolCall
from .program import ProgramConfig, ProgramResult, program_schema, solve_program
from .tools import Tool, ToolRegistry, ToolResult, calculator_tool
from .trace import Trace

__all__ = [
    "AgentResult", "CalcError", "CardLibrary", "Extraction", "extract_inputs", "OllamaModel", "ProgramConfig", "ProgramResult", "Reply",
    "ScriptedModel", "Selection", "Tool", "ToolCall", "ToolRegistry", "ToolResult", "Trace",
    "calculator_tool", "program_schema", "run_agent", "select_cards", "solve_program",
]
