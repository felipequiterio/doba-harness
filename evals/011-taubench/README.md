# 011 — τ-bench with the DOBA harness

## The question

Evals 001–010 use sets we wrote. τ-bench (Sierra, 2024) is an outside
benchmark for the kind of work DOBA's assistant does. A simulated user (an
LLM given a hidden goal) talks to the agent over many turns. The agent has the
domain's tools over a database and a written policy (the "wiki"). A task
passes when the database ends in the expected state and the agent said the
facts the task requires (pass^1).

The question is the thesis on a benchmark we did not write: does qwen3.5:4b
with the harness match Gemini 2.5 Flash?

## Setup (`lib/run_taubench.py`)

- **Tasks and scoring.** τ-bench's own environments, tools, tasks and reward,
  on the test splits: retail (115 tasks) and airline (50). Each task is run
  once (pass^1), with seed 1000 and temperature 0.
- **The agent.** `harness.run_agent` runs between user turns. The model's
  text reply is the `respond` action, which goes to the user. Calling
  `transfer_to_human_agents` ends the conversation. The agent gets 10 tool
  rounds per turn and at most 30 environment steps.
  - The 4B runs locally on Ollama with `num_ctx` 32768 and thinking off.
  - Gemini runs through OpenRouter with reasoning disabled.
- **The user.** τ-bench's LLM user prompt, called through
  `harness.OpenAIModel` (google/gemini-2.5-flash, temperature 0), so every
  condition talks to the same user model.
  - The paper used gpt-4o as the user, so these numbers are not on the
    paper's scale.
  - The prompt says `###STOP###` must be a message on its own. Gemini writes
    "Yes.\n###STOP###", which ends the conversation before the agent can act
    on the yes. The smoke runs hit this 3 times in 12 conversations, always
    right after the agent correctly asked for confirmation.
  - The fix: a stop marker attached to a go-ahead (`harness.confirm.is_yes`)
    is dropped, up to 3 times a conversation. "Thanks!\n###STOP###" still
    ends it.
  - It fired in 0–25 conversations per condition (`user_stops_deferred`).

### Conditions

| harness | what is on |
|---|---|
| weak | the bare loop |
| strong | provenance check on every `*_id` / `*_ids` argument, empty-reply nudge, tool calls written as text, and the **confirmation gate** |

The **confirmation gate** is `harness.confirm.ConfirmGate`. It refuses a write
(`cancel_*`, `modify_*`, `return_*`, `exchange_*`, `book_*`, `update_*`,
`send_*`) unless the user's latest message is a yes. This enforces the
policy's "obtain explicit user confirmation (yes) to proceed" at the tool,
not in the prompt. That is the lesson of eval 010.

## Smoke runs found two harness bugs before the full run

1. **The provenance check refused ids that differed only in punctuation.**
   The user typed "W5442520"; the model sent "#W5442520" (from a tool
   result), and the check refused it. `harness.grounding` now also matches
   on letters and digits only (length ≥ 4).
2. **The user's stop marker attached to a yes** (above).

## Results

| condition | retail (115) | airline (50) | US$ (agent + user) retail / airline |
|---|---|---|---|
| 4B weak | 68% [59–76] | 52% [38–66] | 0.39 / 0.16 (user only) |
| 4B strong | **70%** [61–77] | 52% [38–66] | 0.39 / 0.16 (user only) |
| Gemini weak | 61% [51–70] | 52% [38–66] | 4.26 / 1.45 |
| Gemini strong | 62% [53–70] | 52% [38–66] | 4.50 / 1.64 |
| *4B strong, gate v1* | *66%* | *52%* | |
| *Gemini strong, gate v1* | *56%* | *44%* | |

Paired by task (retail / airline):

- 4B strong − 4B weak: +2 pp [−7, +10] / +0 pp [−12, +12]
- Gemini strong − Gemini weak: +1 pp [−7, +9] / +0 pp [−12, +12]
- **4B weak − Gemini weak: +7 pp [−4, +18]** / +0 pp [−14, +14]
- **4B strong − Gemini weak: +9 pp [−2, +19]** / +0 pp [−14, +14]
- 4B strong − Gemini strong: +8 pp [−2, +17] / +0 pp [−14, +14]

There were no crashes or model errors in any of the 990 conversations.
The text-call recovery and the empty-reply nudge did not fire: both models
call tools natively here.

### Gate v1 refused writes the user had confirmed

The first strong run used a gate where one yes covered one write.
- 94 of its 168 refusals came right after a yes. Most were the second of two
  actions the user had confirmed together ("Yes, I confirm both
  cancellations"), or a retry after the first write failed in the
  environment ("non-pending order cannot be modified").
- The model then asked again, and the user said "I already said yes".

That put strong *below* weak: retail −2 pp for the 4B and −5 pp for Gemini;
airline −8 pp for Gemini.

In v2 (the runs above), a yes covers the writes of the agent turn after it
and lapses with the next user message. It refused no write after a yes; all
88 of its refusals came after a message that was not a yes.

### What the gate buys: policy compliance, not reward

τ-bench's reward checks the final database and the required outputs. It does
not check whether the agent asked first. Without the gate, both models write
before a yes:

| | writes made when the user's latest message was not a yes |
|---|---|
| 4B weak | 32 of 168 (21 tasks) retail, 17 of 57 (8 tasks) airline |
| Gemini weak | 32 of 152 (23 tasks) retail, 15 of 46 (9 tasks) airline |
| both, strong | 0 |

These counts come from a lexical check (`is_yes`), so they are an upper
bound: "Refund order W549 to my card" is an instruction, not a yes. Still,
most of those weak-arm tasks pass anyway (14 of 21 and 15 of 23 in retail),
so the reward cannot see the violation. The gate removes it at no cost to the
score (+1 to +2 pp, n.s.).

On the tasks where the gate refused a write:
- retail: strong passes 17/28 vs weak 18/28 (4B) and 21/30 vs 22/30 (Gemini);
- airline: 4/9 vs 2/9 and 6/12 vs 4/12.

### How the conversations end and what fails

- Most conversations end with the user's stop. Each condition has 8–20 transfers to a human.
- In the weak arm, most failures are a write with the wrong arguments, so the
  final database is wrong: retail 19 of 37 failures (4B) and 22 of 45
  (Gemini); airline 18 of 24 and 12 of 24.
  - Examples: the wrong item or payment method, an exchange for the wrong
    variant, the wrong cabin or bag count.
- The rest are mostly missing outputs and transfers.

The provenance check refused 10 ids in the strong runs:
- 5 were ids the model made up before looking them up (`#W0000001`,
  `sara_doe_496`, a gift-card id). These refusals were correct.
- 5 added the "#W" prefix to a number the user typed ("9502127"). The model
  then recovered by looking up the user's orders.

### Cost and time

The agent's tokens cost US$0 for the 4B (local) and US$4.3–4.5 for Gemini
(retail). The Gemini user simulator costs ~US$0.4 retail and ~US$0.16 airline
per condition. Both runs in total, including gate v1, cost about US$20.

The 4B takes a median 33 s of model time per retail task (14 steps); Gemini
takes 24 s (18 steps). A full 4B retail run takes ~80 min on an RTX 3060.

## Reading for the thesis

- On a benchmark we did not write, qwen3.5:4b with or without the harness is
  **level with Gemini 2.5 Flash or ahead**:
  - retail +7 to +9 pp (n.s., p≈0.15–0.3);
  - airline +0 pp.
  The bare 4B is already level, so the harness does not carry this. The
  4B's ReAct over native tool calls is good enough for this kind of work.
- The harness parts that helped on our sets do nothing here.
  - τ-bench's prompt has no dates to resolve, so the calendar helps nothing.
  - The models call tools natively, so text calls and nudges never fire.
  - The provenance check fires 10 times.
  The confirmation gate buys policy compliance (no write before a yes) at no
  cost to the score. Its v1 shows how a harness rule with the wrong scope
  costs 4–8 pp.
- Caveats:
  - one run per task;
  - Gemini Flash as the user (not gpt-4o);
  - the stop-marker fix;
  - the airline set is small (50 tasks, CI ±14 pp).
  Read this as "the 4B is not behind here", not as "the 4B is ahead".

## Running

The tau-bench repo must be importable. Here it is at
`~/dev/pessoal/ext/tau-bench` with a Python 3.10 venv. Run from `evals/`:

```bash
PYTHONPATH=.:.. ~/dev/pessoal/ext/tau-bench/.venv/bin/python -m lib.run_taubench \
    --env retail --split test --model qwen3.5:4b --harness strong --out 011-taubench/results/retail-4b-strong
PYTHONPATH=.:.. python3 -m lib.taubench_summary 011-taubench/results
```

`--model` takes an Ollama name or an OpenRouter id (`google/gemini-2.5-flash`;
the key is read from `~/.config/doba/openrouter_key`). A run resumes from its
`results.jsonl`. It writes one `messages/NNN.json` per task (agent and user
transcripts).
