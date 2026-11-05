# harness — the DOBA harness core (Python)

The reusable layer between a small local model (`qwen3.5:4b` via Ollama) and
its tools. It turns what the evals learned into code: most apparent model
limits were harness artifacts, the 4B plans well and executes badly, and
thinking costs minutes per answer. Python first, because the evals are Python.
It gets ported to TypeScript once it is stable.

| Module | What it does |
|---|---|
| `model.py` | `OllamaModel` (native `/api/chat`): JSON-schema `format` (constrained decoding), native `tools`, per-call `think`, `done_reason` (cut-off detection). `ScriptedModel` for tests and stubs. |
| `calculator.py` | Safe expression parser and evaluator. Static analysis (names, functions) runs before anything executes. Math failures become errors a model can act on. |
| `tools.py` | `Tool` / `ToolRegistry`: typed JSON-schema arguments, native specs, argument checks, and failures returned as results. The calculator is the first tool. |
| `program.py` | **plan → validate → execute → repair → answer**: the model writes `{"steps": [{"name", "expr"}], "answer"}`, the harness checks it statically, runs it deterministically, and sends back only the problems. |
| `agent.py` | Native tool-calling loop for open-ended tasks. The round cap counts round-trips, and reasoning is never replayed. |
| `trace.py` | Per call: tokens, latency, why it stopped, and context used vs `num_ctx`. Per run: events (rejected plans, repairs). |

```python
from harness import OllamaModel, solve_program

model = OllamaModel("qwen3.5:4b", options={"num_ctx": 8192})
res = solve_program(model, "Circular orbit speed 400 km above Earth, in m/s.",
                    constants={"mu_earth": 3.986004418e14, "R_earth": 6378137.0})
print(res.status, res.value)      # ok 7668.6...
print(res.render())               # every attempt, issue and value
```

Design rules, each traced to an eval finding:

- **Structured output, not text protocols.** The plan is JSON constrained by
  a schema, and tool calls are native. That removes the `<think>`-parsed-as-answer
  and `CALC: a, b, c` class of bugs.
- **Validate before running; never truncate and score.** A plan that uses an
  undefined name (009's `v_t1`), an invented constant (`mu_eff`) or too many
  steps goes back to the model with the specific problem. It is never cut
  short or partially executed.
- **Repair from compact state.** The repair prompt holds the task, the
  model's last program and the problems, plus values computed so far. It
  never holds the reasoning or a replayed chat. Retries are bounded (`max_repairs`).
- **Think only where configured.** `plan_think` and `repair_think` are
  separate. Both default to off.
- **Detect cut-offs.** A reply that stops at the token cap is treated as
  incomplete, and calls near `num_ctx` are flagged in the trace.

Not built yet: self-consistency (sample k plans and vote), a budget manager
across calls, and porting the evals beyond 009's `harness_*` conditions.

Tests run with the evals' suite (`cd evals && uv run pytest` picks up
`../harness/tests`). Eval 009 drives the harness through
`evals/lib/harness_bridge.py`: `make -C evals/009-decomposition-vs-knowledge harness`.
