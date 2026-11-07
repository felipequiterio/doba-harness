"""DOBA harness core: the reusable layer between a small local model and its tools.

- `model`      — Ollama /api/chat client (structured output, native tools,
                 per-call thinking) and a scripted model for tests/stubs.
- `calculator` — safe expression parser/evaluator with static analysis.
- `tools`      — typed tool registry; the calculator is the first tool.
- `units`      — unit parsing and SI conversion.
- `extract`    — input extraction: the model copies numbers + units, the harness converts.
- `knowledge`  — formula cards: BM25 + dependency hop, or model selection.
- `program`    — plan → validate → execute → repair → answer.
- `agent`      — native tool-calling loop with round caps and stop tools.
- `react`      — ReAct for numeric problems (calc + answer tools).
- `strategies` — numeric: plan | react | plan→react | plan→think.
- `toolplan`   — plan-and-execute over tools (references, validation, repair without repeats).
- `toolstrategies` — tool requests: plan | react | plan→react | plan→think.
- `ambiguity`  — refuse a write that picks one of several matches the request does not tell apart.
- `confirm`    — refuse a write until the user said yes to it (one yes, one write).
- `textcalls`  — tool calls a model wrote as text, recovered as structured calls.
- `dates`      — a resolved calendar for the prompt (no weekday arithmetic).
- `trace`      — per-call tokens/latency/context and harness events.
"""

from .agent import AgentResult, run_agent
from .calculator import CalcError
from .dates import calendar_note, date_calc, date_tool
from .extract import Extraction, extract_inputs
from .knowledge import CardLibrary, Selection, select_cards
from .model import OllamaModel, OpenAIModel, Reply, ScriptedModel, ToolCall
from .program import ProgramConfig, ProgramResult, program_schema, solve_program
from .react import ReactConfig, ReactResult, solve_react
from .review import Check, ReviewState, did_what_it_said, looked_up
from .textcalls import parse_text_calls
from .ambiguity import AmbiguityGate
from .confirm import ConfirmGate
from .strategies import StrategyResult, solve_numeric
from .toolplan import ToolPlanConfig, ToolPlanResult, solve_toolplan
from .toolstrategies import ToolStrategyResult, solve_tools
from .tools import Tool, ToolRegistry, ToolResult, calculator_tool
from .trace import Trace

__all__ = [
    "AgentResult", "CalcError", "calendar_note", "date_calc", "date_tool", "CardLibrary", "Extraction", "extract_inputs", "OllamaModel", "OpenAIModel", "ProgramConfig", "ProgramResult", "Reply",
    "ScriptedModel", "Selection", "Tool", "ToolCall", "ToolRegistry", "ToolResult", "Trace",
    "calculator_tool", "program_schema", "run_agent", "select_cards", "solve_program",
    "ReactConfig", "ReactResult", "solve_react", "StrategyResult", "solve_numeric",
    "ToolPlanConfig", "ToolPlanResult", "solve_toolplan", "ToolStrategyResult", "solve_tools",
    "Check", "ReviewState", "did_what_it_said", "looked_up", "parse_text_calls", "AmbiguityGate", "ConfirmGate",
]
