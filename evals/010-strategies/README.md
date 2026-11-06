# 010 — ReAct vs plan-and-execute vs plan with a fallback

## The question

Eval 009 measured one strategy, plan-and-execute: the model writes the whole
program, the harness validates and runs it. Its errors were mostly *valid*
plans with a wrong formula. Two open questions for DOBA's harness:

1. Is plan-and-execute better than ReAct (one tool call at a time, seeing
   each result) with the **same** harness, knowledge and inputs? 009's `mono`
   arm was ReAct with thinking ON and a text protocol, so it does not answer
   this.
2. Does falling back **only when needed** pay: plan first, and on a visible
   failure switch to ReAct or replan with thinking on?

Astrodynamics problems are fully specified up front, which favours planning.
So 010 adds a second suite where the next step depends on what a tool
returns: a fake personal-assistant world.

## Strategies (`harness/strategies.py`, `harness/toolstrategies.py`)

| strategy | what runs |
|---|---|
| `plan` | the whole plan first, validated, run, repaired (≤ 2) |
| `react` | native tool calls one round at a time (`run_agent`) |
| `plan_react` | `plan`; if it still fails, ReAct, told what the plan did and why it failed |
| `plan_think` | `plan`; if it still fails, plan again with thinking on |

Thinking is off everywhere except `plan_think`'s second stage. A fallback
fires only on a **visible** failure (invalid plan, math or tool error, a
reference into an empty result). A plan that runs cleanly with the wrong
formula is not caught: 009 says this is most errors, so expect
`plan_react ≈ plan` on astro.

## Suites

**astro** — 009's 38 problems, calculator only. Cards picked by the model
(`select`, 009's best think-off retriever), inputs extracted from the
statement. ReAct gets `calc(expr, name?)` and `answer(value)`.

**assistant** — 30 requests in Portuguese over `lib/assistant_world.py`
(`datasets/assistant/v1.json`). "Now" is fixed at Tuesday 2026-11-10 09:00.
23 tools: calendar (list/search/create/move/delete), contacts, notes,
files, email, weather, to-dos, plus 5 distractors (currency, stocks,
translate, timer, web search). Kinds: lookup, chain, conditional, loop,
compare, write, no-tool, impossible. **17 are `observe: true`**: the right
calls depend on a result the plan cannot see (is it raining? which task id?
how many items on the list?). Scoring is deterministic: each request lists
checks on the world's end state and on the reply (an email to Carla whose
body has "10"; no email at all; the event still exists; at most one write).
Every request has a golden solution that passes its checks, and doing
nothing fails every request (`tests/test_assistant_world.py`).

The plan-and-execute version for tools is `harness/toolplan.py`: steps are
tool calls whose args reference earlier results (`"$who[0].email"`,
`"{$ev.start}"`). A repair sees the results so far, so it can adapt once
(e.g. an empty contact search), and steps that already ran unchanged are
reused, never re-run.

## Run

    make smoke       # stub, no model: every suite × strategy
    make assistant   # 30 × 4 strategies × N=3 = 360 runs (est. 30–60 min)
    make astro       # 38 × 4 strategies × N=3 = 456 runs (est. 45–75 min)

`summary.md` reports correctness per condition (`<suite>_<strategy>`) with
problem-level CIs, how often the fallback fired, tokens, model time and
calls, the assistant split by `observe`, and paired comparisons.

Not run yet.
