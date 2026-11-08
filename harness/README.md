# harness — the DOBA harness core (Python)

The reusable layer between a small local model (`qwen3.5:4b` via Ollama) and
its tools. It turns what the evals learned into code: most apparent model
limits were harness artifacts, the 4B plans well and executes badly, and
thinking costs minutes per answer. Python first, because the evals are Python.
It gets ported to TypeScript once it is stable.

| Module | What it does |
|---|---|
| `model.py` | `OllamaModel` (native `/api/chat`): JSON-schema `format` (constrained decoding), native `tools`, per-call `think`, `done_reason` (cut-off detection). `OpenAIModel`: any OpenAI-compatible `/chat/completions` (OpenRouter, OpenAI, vLLM) for big-model reference runs; tool-call ids, retries, key from env or a key file. `ScriptedModel` for tests and stubs. |
| `calculator.py` | Safe expression parser and evaluator. Static analysis (names, functions) runs before anything executes. Math failures become errors a model can act on. |
| `tools.py` | `Tool` / `ToolRegistry`: typed JSON-schema arguments, native specs, argument checks, and failures returned as results. The calculator is the first tool. `Tool.hint` / `Tool.recover` add a `NOTE:` to a result or an error (several matches, how to recover), shown to the model only. |
| `program.py` | **plan → validate → execute → repair → answer**: the model writes `{"steps": [{"name", "expr"}], "answer"}`, the harness checks it statically, runs it deterministically, and sends back only the problems. |
| `extract.py` | **Input extraction**, run before the plan when `extract_inputs=True`. The model copies each number *as written, with its unit*. The harness checks that the number appears in the text, converts it to SI, and names it by its unit (`start_altitude_m`, `plane_change_rad`). Problems get a bounded repair. |
| `knowledge.py` | **Formula cards.** `CardLibrary` de-duplicates equal equations (other names become aliases), searches with BM25, and `retrieve` hops from the BM25 seeds to the cards that compute their inputs (matched on the unit and on what the card computes). `select_cards` is one model call: the model picks names from a compact catalogue, constrained by an `enum`. It falls back to `retrieve` on an error or an empty pick. |
| `units.py` | Unit parser (`km^3/s^2`, `degrees`, `min`, ...) → SI factor and name suffix. Spots the numbers written in a text (`35 786`, `1.495 978 707 × 10^11`). |
| `agent.py` | Native tool-calling loop for open-ended tasks. The round cap counts round-trips, reasoning is never replayed, and a `stop_tools` call (`answer`) ends the loop with a structured result. An empty reply is not an answer: the model is nudged once to continue. `review=` runs answer checks before a final answer is accepted. |
| `react.py` | ReAct for numeric problems: `calc(expr, name?)` stores named values, `answer(value)` ends the run. Same inputs as `solve_program`. |
| `strategies.py` | `solve_numeric(strategy=...)`: `plan`, `react`, `plan_react` (ReAct after a failed plan, told what it computed) and `plan_think` (replan with thinking on). Inputs extracted once; one trace. |
| `toolplan.py` | Plan-and-execute over tools: steps are tool calls whose args reference earlier results (`$who[0].email`, `{$who[0].name}`). Validated before running; on a tool error or a bad reference, repaired with the results so far. Unchanged steps that already ran are reused, so a repair never re-sends an email. Options: `respond` (the reply is written after the steps run, from their results) and `max_segments` (a plan may end with `"more": true`, see the results, and plan the rest). A plan that gives up still replies to the user with what was done and why (`reply_on_failure`). |
| `toolstrategies.py` | `solve_tools(strategy=...)`: the same four strategies for tool requests, plus `plan_respond` and `adaptive` (respond + segments). |
| `grounding.py` | Provenance: a tool's `grounded` args (e.g. `send_email.to`) must hold values the model was given (the request or an earlier tool result). An invented address is refused before the call, with an error the model can act on. On in `run_agent` and `solve_toolplan`. |
| `dates.py` | `calendar_note(today)`: this week and next week, one labelled line each, every date with its weekday (PT + EN), plus the rule that a date the user states wins. The model copies dates instead of computing them. `date_calc` / `date_tool()`: one expression over dates, clock times and durations (`2026-11-18 + 2w`, `2026-12-04 - 2026-11-10`, `18:40 + 1h35`, `(10:30 - 09:00) + (16:15 - 14:00)`, `09:00 + 3 * 30min`, plain `180 * 2 / 12`) as a tool; errors say how to fix the expression. |
| `review.py` | Answer review: `looked_up(lookup_tools)` (answered without looking anything up) and `did_what_it_said(write_tools)` ("vou enviar…" with no write). The first check that fires is sent back as a nudge; each fires at most once. |
| `textcalls.py` | `parse_text_calls(text, tool_names)`: tool calls a model wrote as text (`{"name": T, "parameters": ...}`, OpenAI or flat `{"type": T, ...}` shapes), recovered as `ToolCall`s; `run_agent(text_calls=True)` runs them. Calls to invented tools in the exact call shape are kept so the registry can say "unknown tool". |
| `ambiguity.py` | `AmbiguityGate(request)`: `run_agent(ambiguity=...)` refuses a write whose `Tool.targets` value is one of several `Tool.candidates` matches the request does not tell apart (by a word, a date or weekday, or a plural), and lists the matches so the model asks. v6: right on the ask cases, too strict where another tool result settles the match. |
| `confirm.py` | `ConfirmGate(is_write)`: a gate for `run_agent(gates=[...])` that refuses a write unless the user's latest message is a yes (`is_yes`); the caller feeds it the user's messages (`user_said`). A yes covers the writes of the agent turn after it. Eval 011 (τ-bench): no write before a yes, at no cost to pass^1; v1 (one yes, one write) cost 4–8 pp. |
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
- **The model copies, the harness converts.** With thinking off and no
  pre-extracted inputs, the 4B wrote "400 km" as `400` or `40000`.
  Extraction makes unit conversion deterministic, and an extracted number
  must appear in the problem text.
- **Cards by name, not by guess.** BM25 on a problem statement finds the
  card named after the maneuver and misses the ones it is built from
  (009: `vis-viva` was missed in 9 of 38 problems; the statement never says
  "speed"). The hop follows the inputs; `select_cards` lets the model read the
  catalogue, and the `enum` keeps it from naming a card that does not exist.
- **Detect cut-offs.** A reply that stops at the token cap is treated as
  incomplete, and calls near `num_ctx` are flagged in the trace.

Eval 010 (`evals/010-strategies`) compares the strategies on astro and on a
fake assistant world.

Not built yet: self-consistency (sample k plans and vote), a budget manager
across calls, and porting the evals beyond 009's `harness_*` conditions.

Tests run with the evals' suite (`cd evals && uv run pytest` picks up
`../harness/tests`). Eval 009 drives the harness through
`evals/lib/harness_bridge.py`: `make -C evals/009-decomposition-vs-knowledge harness`.
