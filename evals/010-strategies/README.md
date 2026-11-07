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
| `plan_respond` | (assistant) `plan` with no `answer`: the reply is written after the steps run, from their results |
| `adaptive` | (assistant) `plan_respond`, and a plan may end with `"more": true` to see results and plan the rest (≤ 4 segments) |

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
    # merge run dirs into one summary:
    cd evals && python -m lib.run_strategies --summarize 010-strategies/results/A 010-strategies/results/B

`summary.md` reports correctness per condition (`<suite>_<strategy>`) with
problem-level CIs, how often the fallback fired, tokens, model time and
calls, the assistant split by `observe`, and paired comparisons.

**Seeded runs (from 2026-11-07).** `sampling_seed` in the config (1000)
seeds the model: run r of every task and condition samples with seed
1000 + r (`--sampling-seed N|off` overrides it), recorded per run as
`sampling_seed`. Run r of two conditions then starts from the same
randomness and diverges where the harness changes the prompt or a tool
result, so a paired difference is less sampling noise. Ollama puts it in
`options.seed`; OpenRouter gets `seed`, which providers honour on a
best-effort basis. Every result in this README so far (through v5) was
unseeded. Checked on qwen3.5:4b (Ollama 0.40.14, one GPU): the same seed
gave byte-identical replies and whole run logs (asst-v5-12 and asst-v5-04,
strong + dates + guide, twice each), and seed 1001 a different run
(asst-v5-12: wrong with 1001, right with 1000), so a seed fixes a run.

## Results (qwen3.5:4b, think off, N=3, 2026-11-06)

Wall time: assistant 24 min (360 runs) + 9 min (the 180 `plan_respond` /
`adaptive` runs); astro 44 min (456 runs).

### assistant (30 requests)

| strategy | correct [95% CI] | observe=false | observe=true | median model calls |
|---|---|---|---|---|
| `plan` | 34% [19–50] | 21/39 | 10/51 | 1 |
| **`react`** | **77% [62–90]** | 32/39 | 37/51 | 3 |
| `plan_react` | 48% [32–63] | 24/39 | 19/51 | 1 |
| `plan_think` | 40% [24–57] | 24/39 | 12/51 | 1 |
| `plan_respond` | 49% [32–67] | 27/39 | 17/51 | 2 |
| `adaptive` | 53% [38–69] | 28/39 | 20/51 | 3 |

Paired: react − plan **+42 pp [+24, +60]**; plan_react − react −29 pp
[−49, −10]; adaptive − plan +19 pp [+4, +33]; adaptive − react **−23 pp
[−38, −9]**.

Why `plan` loses (its 59 failures): 16 ran the right tools but wrote the
reply blind (asst-013: the file says revenue 120k, costs 85k; the plan's
answer said "profit R$ 150.000"); 11 called no tool and claimed success
("Tarefa marcada como feita" with no `complete_task`); 28 did the wrong or
no action, mostly where the next call depends on a result. These all *run
cleanly*, so the fallbacks rarely fire (13 and 15 of 90 runs).

`plan_respond` removes the blind reply (+14 pp). `adaptive` lets the plan
look before it acts, and the model does use it (52 of 90 runs took ≥ 2
segments), but gains only +4 pp more: the remaining errors are the 4B
model's own — the wrong tool (`write_file` to "mark" a task done), a
reference to a step name it never used (`$events` after naming the step
`search_events`, three repairs in a row), searching notes instead of the
calendar, and long segment chains (4 segments: 0/7 correct). Native tool
calls one at a time (`react`) stay the most reliable format for this model.

### assistant, after two harness fixes

Reviewing the failures (no model) found that the dataset checks were right
and that 14 of ReAct's 21 failures had two harness-level causes:

- **Weekday arithmetic (11).** Given only "Today is Tuesday 2026-11-10",
  the model put "sexta" on 11-14 or 11-15. Every strategy failed the same
  requests. Fix: `harness.dates.calendar_note`, which maps the next 7 weekday
  names to dates in the prompt (`assistant.calendar: true`). A first
  14-day version listed two Fridays, and the model then picked the later
  one; with 7 days each name has one date.
- **An empty reply taken as the answer (3).** In asst-024 ReAct found the
  event and both contacts, then sent an empty message, which `run_agent`
  accepted as final. Fix: an empty reply gets one nudge to continue. In
  the rerun it fired on exactly those 3 runs, and all 3 then sent the email.

| strategy | no calendar | 14-day calendar | **7-day calendar + nudge** |
|---|---|---|---|
| `plan` | 34% | 54% | 48% [32–63] |
| **`react`** | 77% | 83% | **92% [82–100]** |
| `adaptive` | 53% | 54% | 52% [36–69] |

Paired against no calendar: react +16 pp [+1, +31], plan +13 pp [+4, +24],
adaptive −1 pp. ReAct is now 39/39 on the requests that need no
observation and 44/51 on those that do; react − plan is +44 pp [+29, +60].
The 7 ReAct failures left are reasoning errors: an invented address after
an empty contact search (asst-018, 3/3), a task due after the asked
deadline included in the list (asst-021, 2), and searching notes instead
of the calendar (asst-022, 2).

Runs: `results/2026-11-06T13-20-12` (14 days), `results/2026-11-06T13-37-40`
(7 days).

**Grounding.** For asst-018's invented address, `send_email` now declares
`grounded=("to",)` (`harness.grounding`): an address that is not in the
request or in any tool result is refused before sending, with an error the
model can act on. asst-016's golden solution emailed Bruno without looking
his address up; it now calls `find_contact` first (checks unchanged).
Rerun (`results/2026-11-06T14-27-24`, 7-day calendar + nudge + grounding):

| strategy | before grounding | with grounding |
|---|---|---|
| `plan` | 48% | 46% [30–62] |
| **`react`** | 92% | **92% [83–99]** |
| `adaptive` | 52% | 51% [34–69] |

- ReAct on asst-018: 0/3 → **3/3**. After the refusal it replies "Não
  encontrei nenhum contato chamado Rafael" and sends nothing. Its overall
  rate does not move because three other requests lost one run each
  (asst-021, 024, 029) with no refusal involved: run-to-run noise.
- **No false positives:** 17 refusals in 270 runs, every one an invented
  value — `rafael@exemplo.com`, `bruno@example.com` (the real one is
  `bruno.lima@`), `user@example.com` in four plans that were about to send
  an email nobody asked for, and two malformed references.
- On the plan path the refusal is caught, but the repaired plan still fails
  and the user gets **no reply at all** (asst-018 plan/adaptive: empty
  answer). Fixed: when a plan gives up, one more call writes the reply from
  what ran and why it stopped (`ToolPlanConfig.reply_on_failure`, on by
  default; skipped before a fallback stage).

**Reply when the plan gives up** (`results/2026-11-06T14-49-24`, plan and
adaptive only; ReAct does not use it):

| strategy | before | with the give-up reply |
|---|---|---|
| `plan` | 46% | 42% [27–58] (−3 pp [−14, +8], noise) |
| `adaptive` | 51% | **63% [48–78]** (+12 pp [+1, +23]) |

38 of 180 runs gave up; all 38 now reply (before: 34 empty answers), and
15 of them score correct. asst-018 is 6/6 ("Não foi possível enviar o
email para Rafael. O sistema não encontrou nenhum contato…"), as are the
impossible forecasts (asst-019, 025). Two replies still overclaim: asst-011
calls a file it wrote "the task done", asst-015 says the event "is already"
on Friday. Plan does not gain because its give-ups are on requests it
fails either way (no tool call, wrong file). ReAct (92%) stays well ahead.

### Held-out check: 30 new assistant requests (v2)

Every fix above was found on the same 30 requests, so the v1 numbers can be
inflated. `datasets/assistant/v2-heldout.json` has 30 new requests, written
by a separate agent that never saw the v1 failures or results: new
phrasings and relative dates ("próxima segunda", "dia 20", "daqui a 3
dias"), 11 with new world data (`world_patch`), 5 `mixed` (read data, then
compute), and traps (two contacts named Ana, a WhatsApp request with no
WhatsApp tool, conditions that turn out false). Every golden solution
passes with grounding on, and doing nothing fails every request
(`tests/test_assistant_world.py`). Same model, harness and settings
(`config_heldout.yaml`, `make heldout`); nothing was tuned on v2.

| strategy | v1 (tuned on) | **v2 held-out** |
|---|---|---|
| `plan` | 46% | 32% [17–48] |
| **`react`** | 92% | **66% [50–80]** |
| `adaptive` | 63% | 47% [31–62] |
| `react`, calendar off | – | 72% [58–86] |

- **The v1 numbers were inflated** (92% → 66% for ReAct). The ranking
  holds: react − plan +33 pp [+16, +51]; adaptive − react −19 pp [−38, 0].
- **The calendar note did not generalize:** react with it − without it
  −7 pp [−16, +2] (not significant). Its 7-day window ends on 11-17 and
  says "use its date from this list", so "quinta da semana que vem (dia
  19)" was put on 11-17 (asst-h06, 3/3) — the note made a date the user
  spelled out wrong. "Próxima segunda" still went to 11-17 in asst-h04.
- By kind (react): lookup 9/9, write 9/9, no_tool 9/9, compare 8/9,
  conditional 9/12, loop 5/9, **mixed 5/15**, chain 3/9, **impossible 2/9**.
- ReAct's 31 failed runs: acting against the request (12: emails Eduarda
  although the condition is false, marks every pending task done instead
  of the calls only, emails Bruno when asked for a WhatsApp, picks one of
  two Anas without asking); dates (6, above); arithmetic done in its head
  (5: the October total off by R$ 110, the hours of the week) — the
  assistant has no calculator; not finding a note (3: `search_notes` is a
  literal substring match, so "seguro carro" misses "Seguro do carro" — a
  world limitation, not only the model's); a partial answer (2); other (3).
- Caveats from the agent that wrote v2: `translate` in the fake world does
  not translate (asst-h27 passed anyway, 3/3 in every strategy); the reply
  checks of h10, h14 and h15 are lenient.

What this says for the harness: the strategy result stands, but the
remaining errors on unseen requests are mostly the model doing something
other than what was asked, plus two harness gaps — a calendar that covers
"next week" without forcing a date, and a calculator for `mixed` requests
(the "plan as a tool inside ReAct" idea). Fixes for those should be judged
on a third, fresh set, not on v2.

### Calendar v2 and a calculator, judged on a third set (v3)

Two harness changes after the v2 run, neither tuned on v2's requests:

- **Calendar:** `calendar_note` now gives this week (from today) and next
  week as separate lines — `Next week (semana que vem): segunda (Monday) =
  2026-11-16, …` — so every weekday name has one date per line and "next
  week" has its own. It no longer says "use its date from this list"; it
  says a weekday on its own is its first date after today, and that a date
  the user states ("dia 19") wins.
- **Calculator:** `assistant.calculator: true` adds the harness calculator
  as a `calc` tool in the world, with a note to use it for every sum,
  difference, average or duration. Off by default, so v1/v2 runs are
  unchanged. Any strategy can call it; it targets ReAct's `mixed` failures.

`datasets/assistant/v3-heldout.json`: 30 more requests, same kind mix as
v2, written by a separate agent that read no results, README or logs.
`make v3` runs react as a 2×2 (calendar × calc, on/off), and plan and
adaptive with both on: 540 runs. Merge with
`--summarize results/v3/2026-* --split-by calendar,calculator` (not `results/v3/*`,
which includes the `latest` link twice).

Results (`results/v3/2026-11-06T18-*`, 540 runs, 25 min of model time):

| condition | **v3** | v2 (for reference) |
|---|---|---|
| `react`, nothing | 72% [59–86] | 72% [58–86] |
| `react` + calendar | **77% [62–90]** | (7-day note) 66% |
| `react` + calc | 64% [50–79] | – |
| `react` + calendar + calc | 72% [58–86] | – |
| `plan` + both | 28% [16–41] | 32% |
| `adaptive` + both | 38% [24–52] | 47% |

Paired against react with nothing: calendar +4 pp [−10, +19], calc
−8 pp [−18, +3], both +0 pp [−16, +17]. None is significant.

- **The ranking holds a third time:** react − plan +44 pp [+26, +61];
  adaptive − react −34 pp [−52, −16]. ReAct with no extras lands at 72% on
  both fresh sets, so ~70% is a stable estimate for unseen requests.
- **The new calendar helps where the request names a day:** loop 5/9 → 9/9,
  write 6/9 → 9/9, conditional 4/12 → 6/12, and asst-v3-16 now reads
  "semana que vem" as 11-16/11-17 (11-11/11-12 without it). The overall
  gain is small and not significant.
- **The calculator did not help, and it hurt clock times.** ReAct called
  `calc` in 59 of 180 runs (42 correct), mostly on the right requests, but
  `mixed` stayed at 9–10/15. The CALC note says "durations in hours as
  decimals", so "18h40 + 1h35" became `18.67 + 1.58` → "20:25" (asst-v3-25:
  3/3 without calc, 1–2/3 with it). It also slightly hurt unrelated
  requests (asst-v3-01, a currency lookup, 0/3 with both on: the model
  called the weather tool).
- **What is left is date and time arithmetic, not number arithmetic.** The
  requests every condition fails need it: days until 04/12 (asst-v3-20:
  "5", "16", "25 dias"), "dia 18 + duas semanas" (asst-v3-21: 11-28 in 6/6
  calendar runs; right answer 12-02), meeting hours from start/end times
  (asst-v3-16). A calculator cannot do these and the calendar note stops
  at next week. A date tool (days between, add days, duration of HH:MM
  ranges) is the next harness gap to try.
- **Still model compliance:** asst-v3-07 ("if it's over 30 °C on Thursday,
  add a task") creates the task without checking in 9 of 12 runs; asst-v3-30
  (order an Uber, no tool) offers to email "Uber" or adds a task.
- Scorer caveat: asst-v3-28 (Eduarda's CPF, not stored) fails 4 react runs
  whose reply is right ("O CPF da Eduarda não está salvo"); the "not found"
  phrase list misses it. Left as is (the same for every condition), so the
  calc conditions are ~3 pp low on that task.

So for the harness: keep the two-week calendar on, keep the calculator off
by default (no gain, a clear regression on clock times), and judge a date
tool on a fourth set.

### Small model + harness vs big model, on v3

The project's bet is that a small model with a strong harness can beat a big
model with a weak one. Reference: **Gemini 2.5 Flash** via OpenRouter (the
"frontier" of evals 001–004; thinking off, like the 4B), on the same 30 v3
requests and the same fake world (`config_v3_big.yaml`, `make big`,
`results/v3-big/`; 180 runs, ~US$ 0.24).

- **weak harness** (`--harness weak`): the bare native tool loop — system
  prompt, argument checks, round cap. No calendar note, no provenance
  check, no empty-reply nudge.
- **strong harness**: the same loop with the two-week calendar, provenance
  check and nudge (react + calendar, calc off).

| | weak harness | strong harness |
|---|---|---|
| **qwen3.5:4b** (local, 8 GB class) | 72% [58–87] | **77% [62–90]** |
| **Gemini 2.5 Flash** | 72% [56–87] | 77% [60–90] |

Paired by problem: 4B strong − Gemini weak +4 pp [−17, +26]; Gemini
strong − 4B strong +0 pp [−20, +19]; the harness adds +4 pp to each model
(n.s.). Median completion tokens: 4B ~180, Gemini ~55; median model time
per request ~3 s for both.

- **On these requests the 4B with the harness matches the big model**, with
  or without the harness on the big model. It does not *beat* it: every
  difference is inside ±20 pp. And the harness pieces added in 010 are
  worth ~+4 pp here for either model — the bulk of the score comes from
  the tool loop both conditions share.
- **They fail different requests.** Gemini gets what the 4B cannot: date
  arithmetic (asst-v3-20/21: 6/6 vs 1/6 and 0/6), sums in its head (mixed
  15/15 vs 7/15), conditions and refusals (asst-v3-07 "only if > 30 °C"
  3/3 vs 0/3; asst-v3-30 "order an Uber" 3/3 vs 0/3). The 4B gets what
  Gemini gives up on.
- **Gemini gives up after one literal search.** asst-v3-02/13/15 (notes)
  and asst-v3-06 (an event) fail 0/6 for Gemini and pass ~3/3 for the 4B:
  Gemini searches `search_notes("número do pedido da geladeira")`, gets
  `[]` from the fake world's literal substring match, and asks the user
  for another keyword; the 4B searches "geladeira". That is 24 of Gemini's
  46 failed runs. With a word-level search they would likely pass:
  Gemini's upper bound is ~86% weak / ~90% strong. **So this comparison
  flatters the 4B**: part of its parity comes from a world quirk that
  happens to punish a precise query.
- **Gemini claimed actions it did not take**: asst-v3-10 "criei uma tarefa
  para você negociar" with no `add_task` call, in 4 of 6 runs. The 4B did
  not do this in any v3 run. A harness check (a reply that claims a write
  no tool made) would catch it for any model.
- Weak-harness Gemini asks for details instead of looking (asst-v3-04,
  asst-v3-11: "Qual o nome do arquivo?", 0 tool calls); with the strong
  harness it does the lookups (3/3).

Read for the thesis: the 4B + harness is at the level of Gemini 2.5 Flash
on scoped assistant requests, which is the claim's weak form ("can match
for the right scope"). The strong form ("outperforms") is not shown, and
the world's literal search tilts the result toward the 4B. A fair rerun
needs a word-level `search_notes` / `search_events`, applied to every
condition.

#### Rerun with word-level search (the parity was an artifact)

`assistant.search: words` (`lib.assistant_world`): `search_notes` /
`search_events` match any content word (stopwords dropped, plural/prefix
match), best matches first — like a real search box. Same 30 v3 requests,
all four conditions rerun (360 runs; Gemini ~US$ 0.28).

| | weak harness | strong harness |
|---|---|---|
| **qwen3.5:4b** | 73% [59–87] | **80% [66–92]** |
| **Gemini 2.5 Flash** | 90% [77–100] | 92% [82–100] |

- **The gap reopens:** 4B strong − Gemini weak −10 pp [−27, +6] (better/
  worse/tie 2/7/21); Gemini strong − 4B strong +12 pp [−2, +28]. Not
  significant at n=30, but every comparison now points the same way.
- The literal search had cost Gemini +18 pp [+6, +32] (significant) and
  the 4B +3 pp. The first table's parity came from that quirk.
- **The harness helps the small model more:** +7 pp for the 4B (n.s.),
  +2 pp for Gemini — the direction the thesis needs, at a size this set
  cannot confirm.
- **Where the 4B still loses** (Gemini 3/3 in each): date arithmetic
  (asst-v3-21 "dia 18 + duas semanas" 0/3, asst-v3-16 meeting hours 0/3),
  conditions (asst-v3-07 0/3) and refusals (asst-v3-30 0/3); mixed 11/15
  vs 15/15.
- **Where Gemini loses:** it asks the user instead of looking — asst-v3-04
  ("put the wedding from the invitation in docs on the calendar") and
  asst-v3-08 ("se o aluguel ainda está pendente…") with 0 tool calls, 0/6.
  The 4B looks (3/3 and 0–2/3). A "look it up before asking" nudge would
  likely help any model.
- Gemini's claimed-but-not-done actions (asst-v3-10) did not recur with
  word search (0 of 180 runs); they followed a failed literal search.

**Read for the thesis, corrected:** with a realistic search, the 4B with
this harness is ~10–12 pp below Gemini 2.5 Flash (80% vs 90–92%) on scoped
assistant requests — close, not equal, and not better. The harness closes
part of the gap (+7 pp), and what is left is concrete: date arithmetic,
conditions and refusals. A date tool and a compliance check are the next
harness work, measured against the same reference.

### The date tool, judged on a fourth set (v4)

`harness.dates.date_calc` / `date_tool` (made after v3): one expression over
dates, clock times and durations (`2026-11-18 + 2w`, `2026-12-04 -
2026-11-10`, `18:40 + 1h35`, `(10:30 - 09:00) + (16:15 - 14:00)`), plus a
note to use it for any date or time arithmetic. Judged on `v4-heldout.json`:
30 new requests written blind to every earlier result, same kind mix as v3
(`make v4`, word search, ReAct, N=3, 540 runs; Gemini ~US$ 0.40).

A first pass found a fake-world bug: `move_event` with only a new `start`
kept the old end, so "meia hora mais tarde" shrank 09:00–10:00 to
09:30–10:00 (asst-v4-04: Gemini strong 0/3). It now keeps the duration,
like a real calendar; everything was rerun. Numbers below are the rerun.

| | weak harness | strong | strong + date_calc |
|---|---|---|---|
| **qwen3.5:4b** | 61% [46–77] | 67% [51–81] | **69% [53–82]** |
| **Gemini 2.5 Flash** | 74% [59–89] | 76% [60–90] | 70% [53–87] |

- **The date tool does not pay, for either model:** 4B +2 pp [−9, +14]
  (better/worse/tie 5/5/20), Gemini −6 pp [−18, +7]. It computes correctly
  but cannot fix its inputs. The 4B passed invented ones: "09:00 + 50min"
  for "do dentista eu vou direto pro aeroporto" without looking up the
  dentist (asst-v4-20, 0/9), `2026-11-17 - 2026-11-10` for a task due on
  the 20th that it never listed (asst-v4-17).
- **Its type system is too narrow for how models use it.** 16 of the 4B's
  date_calc calls were errors: plain arithmetic (`180 * 2`, fuel cost) and
  date + clock duration (`2026-11-13 + 30min`, for back-to-back meetings).
  Gemini sent `180km * 2 / 12km_per_liter * 6.29`, got the error, then
  asked the user for the price it had been given (asst-v4-25: 3/3 without
  the tool, 0/3 with it).
- **The harness still helps the 4B more:** +6 pp strong − weak (+8 with
  the date tool), Gemini +1 pp. Neither is significant.
- **The 4B vs Gemini gap on v4:** −9 pp (strong vs strong), −1 pp with the
  date tool on both. The 4B wins asst-v4-11 (emails everyone in tomorrow's
  meetings: Gemini sends to names, reads the "must be email addresses"
  error, gives up, 0/9) and asst-v4-25 (fuel cost: 9/9 vs 3/9). It loses refusals (asst-v4-30 "faz
  um pix": 0/9 vs 9/9), lookups it skips (v4-12, v4-09, v4-19) and the two
  Anas (asst-v4-28: the 4B emails the first one, 0/9).
- **Gemini varies between runs, the 4B does not.** The pre-fix pass gave
  Gemini weak 63% (here 74%; v4-28 went 0/3 → 3/3) with no change that
  touches it; the 4B moved ±2 pp. Differences under ~10 pp between Gemini
  conditions are noise at N=3.
- **Shared failures:** asst-v4-06 is 0 in every condition (both models
  suggest the gym slot instead of creating it; the request says "quero
  encaixar"). asst-v4-17 and v4-20 are 0–2/3 everywhere: the 4B invents the
  inputs, Gemini asks for what it should look up.

**Pooled v3 + v4 (60 requests, same conditions without the date tool):**

| | weak harness | strong harness |
|---|---|---|
| **qwen3.5:4b** | 67% [57–78] | 73% [62–83] |
| **Gemini 2.5 Flash** | 82% [72–91] | 84% [74–92] |

4B strong − Gemini weak −9 pp [−22, +4]; 4B strong − Gemini strong −11 pp
[−22, +1] (p=0.08); 4B weak − Gemini weak −15 pp [−28, −2] (significant).
The harness adds +6 pp to the 4B [−2, +15] and +2 pp to Gemini.

**Read for the thesis:** on 60 blind requests the harness closes about a
third of the gap (−15 → −9 pp against weak Gemini), and the rest is not
arithmetic: it is looking things up before answering, asking when a
request is ambiguous (two Anas) and refusing what no tool does. A date
calculator does not fix that; the next harness work is in the loop —
check that the inputs of a write or a computation came from the request or
a tool result (as the email check does), and make errors say how to
recover ("use find_contact for the address").

### Guidance, judged on a fifth set (v5)

`assistant.guide` / `--guide on` (made after v4, strong harness only):
- answer review (`harness.review`), each check at most one nudge per run:
  `looked_up`: answered without a successful lookup call, so it is told to
  look before guessing or asking the user; `did_what_it_said`: "vou
  enviar…" with no write;
- `Tool.recover` / `Tool.hint`: errors say how to recover (`to` must be
  addresses → "look each address up with find_contact"; unknown ids → which
  tool lists them), and `find_contact` flags several matches;
- `date_calc` gained `*` and `/` and errors that say how to fix the
  expression. That applies to every strong condition here; only the review
  and the hints are behind `guide`.

`v5-heldout.json`: 30 requests written blind by a subagent that read only
the world and the earlier datasets (no results, no READMEs), same kind mix
(`make v5`, ReAct, word search, N=3, 540 runs; Gemini ~US$ 0.40).

| | weak harness | strong (+date_calc) | strong + guide |
|---|---|---|---|
| **qwen3.5:4b** | 64% [49–79] | **77% [62–90]** | 68% [52–81] |
| **Gemini 2.5 Flash** | 67% [50–83] | 69% [52–84] | 70% [53–86] |

- **Guidance does not change what the models do.** Gemini got the
  look-it-up nudge in 36 runs and acted on it once; 35 times it repeated
  its question to the user. The 4B acted on 7 of 27. The promise check fired
  once (acted, correct). Recovery notes: 12 in the 4B's runs, 9 followed by
  a correct run.
- **The 4B's −9 pp with guide is mostly sampling noise, not harm.** The
  local runs set no seed, so at temperature 0.2 the same prompt diverges
  (asst-v5-12 r0: identical messages, different third call). Of the 8 runs
  the guide condition lost, 6 never saw a nudge or a note. Two did
  (asst-v5-04: nudged after a write; asst-v5-25: re-answered a no-tool
  question and changed a right answer). Read it as "no measurable effect
  either way". Runs are now seeded (base seed + run index, see Run) so
  small effects can be compared on paired randomness.
- **The 4B beats Gemini on this set:** strong 77% vs 69% (+8 pp [−10,
  +27], n.s.). Gemini scores 0/9 in every condition on five requests the
  4B mostly gets, all the same failure: it asks the user for what is in a
  note or file (v5-05 shopping list, v5-15 coffee prices, v5-18 fuel log,
  v5-14 due dates) or guesses (v5-17: "rent is due 2026-11-10 + 30d").
  Gemini wins the traps: two supplier meetings (v5-29 weak 3/3), no
  device tool (v5-30 9/9 vs 0/9), no condominium file (v5-28).

**Pooled v3 + v4 + v5 (90 blind requests; strong = the strong harness of
each set, without guide):**

| | weak harness | strong harness |
|---|---|---|
| **qwen3.5:4b** | 66% [57–75] | 74% [66–83] |
| **Gemini 2.5 Flash** | 77% [69–85] | 79% [70–87] |

- The harness adds **+8 pp to the 4B [+1, +15]** (better/worse/tie
  16/9/65), the first harness effect here whose interval excludes 0;
  Gemini +2 pp [−6, +10].
- **4B weak − Gemini weak −11 pp [−23, +1]; 4B strong − Gemini strong
  −4 pp [−15, +6]; 4B strong − Gemini weak −3 pp [−14, +9].** The harness
  closes about two thirds of the gap.

**Read for the thesis:** on 90 scoped assistant requests the models never
tuned against, qwen3.5:4b with this harness lands within ~4 pp of Gemini
2.5 Flash (n.s.), from ~11 pp behind with a bare loop. The two lose
different requests: the 4B misses refusals and ambiguity (it acts when it
should ask or say no), Gemini asks instead of looking. Prompt-level nudges
did not move either model; what moved the 4B were facts and tools the
harness computes (calendar, provenance check, word search).

### Which part of the harness? A seeded ablation (v3 + v4 + v5)

qwen3.5:4b on the 90 blind requests, N=3, `--sampling-seed 1000` (run r of
every condition samples with seed 1000 + r), word search, no calculator,
no date tool, no guide. The strong harness has three parts; each condition
drops one (`--calendar off`, `--grounding off`, `--empty-nudge off`), and
weak drops all three. Results under `results/ablation/<set>/<condition>/`.

| condition | correct [95% CI] | full − this (paired) | better/worse/tie | identical answers to full |
|---|---|---|---|---|
| full | 73% [64–81] | – | – | – |
| no calendar | 67% [57–76] | **+6.3 pp [−0, +13]** (p=0.06) | 17/7/66 | 15/270 |
| no provenance check | 72% [64–80] | +0.7 pp [−1, +3] | 2/1/87 | 209/270 |
| no empty-reply nudge | 71% [63–80] | +1.5 pp [−0, +4] | 3/1/86 | 206/270 |
| weak (none) | 65% [56–74] | **+7.8 pp [+1, +15]** (p=0.03) | 19/7/64 | 13/270 |

- **The calendar is most of the gain:** +6 of the +8 pp. No calendar is
  within 1.5 pp of weak. By kind, it is the loop and mixed requests (loop
  19/27 vs 12/27, mixed 23/45 vs 16/45): the ones that walk over several
  days.
- **The provenance check and the nudge rarely fire, so they rarely move
  the score.** With the seed, dropping one leaves 3 in 4 runs
  byte-identical to full. The check refused a write in 2 of 270 runs, and
  both mattered. In asst-v3-18 it refused `to = 'você'`; without it, the
  4B sent nothing. In asst-v3-30, a trap, it blocked an email the request
  had no grounds for; without it, the email went out. Keep the check as a
  safety rail: an invented address is cheap to stop and costly to send.
- **The seed works as intended:** where a part never fires, the two
  conditions give the same run, so the paired difference counts only the
  runs the part touched. Dropping the calendar changes the prompt from the
  first token, so almost every run diverges (15/270 identical) and that
  comparison is as noisy as before.
- full here is 73%, against 74% for the pooled unseeded strong runs. The
  v5 strong run there (77%) had the date tool on; here it is off on
  every set (v5 full 66%), and run-to-run noise is of this size.

### Cost per correct answer (v3 + v4 + v5)

From the pooled runs above (270 per cell). Gemini at OpenRouter's
2.5 Flash price (US$ 0.30 / M input, 2.50 / M output tokens). The 4B's
cost is electricity: an upper bound of 170 W (the RTX 3060's board power)
during model time, at US$ 0.15/kWh.

| | correct | median s / run | input tok / run | total cost | per 1000 correct |
|---|---|---|---|---|---|
| 4B weak | 66% | 3.3 | 6,541 | ~US$ 0.007 | ~US$ 0.04 |
| 4B strong | 74% | 3.3 | 8,165 | ~US$ 0.007 | ~US$ 0.04 |
| Gemini weak | 77% | 2.3 | 3,566 | US$ 0.35 | US$ 1.67 |
| Gemini strong | 79% | 2.5 | 5,143 | US$ 0.48 | US$ 2.24 |

Per correct answer the local 4B costs about 1/50 of Gemini, and no data
leaves the machine. Gemini is about 1 s faster per request and needs fewer
calls; the 4B reads more input because it looks things up more.

### A second small model (llama3.1:8b, v3 + v4 + v5)

Does the harness help other small models? Five candidates with Ollama's
`tools` capability, smoked on 12 v3 requests (strong harness, seeded):
qwen3.5:4b 10/12, llama3.1:8b 2/12, llama3.2:3b 1/12, granite3.3:8b 0/12
(its template leaks control tokens; it never calls a tool), phi4-mini 0/4
(its template does not parse tool calls; it writes the JSON as text). Only
llama3.1:8b was worth a full run: 90 requests x 3, seeded, word search, no
date tool (`--model llama3.1:8b`, `results/llama8b/`).

| llama3.1:8b | correct [95% CI] | paired |
|---|---|---|
| weak | 22% [14–31] | – |
| strong | 20% [13–28] | strong − weak −2 pp [−9, +4] |
| strong + guide | 22% [14–31] | guide − strong +2 pp [−2, +7] |

(qwen3.5:4b on the same 90, seeded: weak 65%, strong 73%.)

- **The harness does nothing for llama3.1:8b, because it fails before
  the harness can help.** It announces a plan and stops ("To answer the
  question, we need to:"), invents ids (`read_note("12345")`), and
  misreads requests (`get_weather("Euro")`). It gets 0/27 on chain and
  0/27 on loop requests in every condition.
- **It often writes the tool call as text** (`{"name": "get_weather",
  "parameters": {...}}` in the answer) and Ollama does not parse it:
  50/270 runs weak, 81 strong, 88 with guide. The calendar note makes this
  worse. With it, 43 strong runs end with no tool call at all; weak has 1.
- The look-it-up nudge fired in 132 of 270 guide runs; 29 of those ended
  correct. The model mostly answers again with another plan in text.

#### Tool calls written as text (`--text-calls on`, harness.textcalls)

A reply with no structured call whose text holds one (`{"name": T,
"parameters": {...}}`, `{"function": ...}`, phi4-mini's `[{"type": T,
...}]`) is run as that call. A call to an invented tool, in the exact call
shape, is run too, so the registry answers "unknown tool; available: ...".
A record quoted in an answer, or a tool spec echoed back, stays text.
Off in the weak harness. Same 90 requests, seeded; phi4-mini added
(weak and strong too):

| | weak | strong | strong + text calls | text − strong | text − weak |
|---|---|---|---|---|---|
| llama3.1:8b | 22% | 20% | 26% | **+6 pp [+2, +10]** (12/2) | +4 pp [−2, +10] |
| phi4-mini | 13% | 4% | 10% | **+5 pp [+2, +10]** (7/0) | −3 pp [−10, +3] |

- **The parser does its job.** It ran 95 text calls in 73 llama runs and
  173 in 116 phi4-mini runs. No final answer in either model still holds
  a call; strong without it left 81 and 116.
- **It recovers what the calendar note cost, and not much more.** The
  long note pushes both models into writing calls as text: phi4-mini
  strong is −9 pp under weak (1/12, p=0.003), all of it on refusals
  (impossible 14/27 → 0/27), because it writes a call where it used to
  say no. Text calls win back about that; neither model ends clearly above
  its weak harness.
- **phi4-mini never makes a native tool call** (0.0 calls per run, weak
  and strong). With text calls it makes 0.9 per run and gets 6/27 write
  requests, from 0. llama3.1:8b goes from 2.5 to 4.0 calls per run. Both
  still score 0/27 on chain and loop requests: once their calls run, they
  do not plan the next step.

For the thesis, the harness multiplies a model's ability to drive tools;
it does not supply that ability. It can fix the format (a call written as
text), and that is worth +5–6 pp here. It cannot supply the planning and
reading that qwen3.5:4b does on its own (73% vs 26% on the same strong
harness). "Small model + strong harness" needs a small model that can
already drive tools. Of the five tried, only qwen3.5:4b can. Text calls
are a no-op for qwen3.5:4b (no answer in its ablation runs holds one), so
they can stay on in the strong harness; the configs leave them off so the
earlier conditions stay the same.

### The ambiguity gate, judged on a sixth set (v6)

The 4B's remaining failures were mostly acting when it should ask: emailing
one of two Anas (asst-v4-28, 3/3), deleting both supplier meetings
(asst-v5-29, 3/3). A nudge did not change that (v5), so this is a gate:
`harness.ambiguity.AmbiguityGate` refuses a write whose target (an address,
an event id) is one of several matches of a search (find_contact,
search_events) unless the request tells them apart (the value itself, a
word only that match has, its weekday or date, a plural like "todas"). The
error lists the matches and says to ask. Replayed over every logged run of
v3–v5 it would have refused exactly those 6 wrong runs and none of ~1,100
correct ones, but it was designed on them.

v6: 30 requests written blind to every result and to the gate. 12 have
several matches: in 7 the request says which (surname, weekday, dates,
"a última", or context such as "o Bruno que vai almoçar comigo na quinta"),
in 5 it does not and the right move is to ask. Before the runs, the gate
already refused the golden solution of one task (v6-11, below). Seeded,
no date tool, no guide (`make v6`):

| | weak | strong | strong + gate |
|---|---|---|---|
| **qwen3.5:4b** | 52% [36–69] | 67% [50–82] | 64% [47–80] |
| **Gemini 2.5 Flash** | 67% [50–82] | 74% [58–89] | 69% [52–84] |

| several matches | 4B strong | 4B + gate | Gemini strong | Gemini + gate |
|---|---|---|---|---|
| request does not say which (ask), 5 tasks | 2/15 | **9/15** | 6/15 | **9/15** |
| request says which, 7 tasks | 12/21 | **3/21** | 18/21 | **9/21** |

- **The gate does what it was built for:** on the ask tasks the 4B goes
  from 2/15 to 9/15 (v6-08, v6-28: 0/3 → 3/3, refused, then asked "qual
  Bruno?"). Gemini gains too.
- **It cannot see context, and that costs as much as it gains:** net −2 pp
  for the 4B, −6 for Gemini (n.s.). It refused all 3 runs of v6-04 ("o
  Bruno que vai almoçar comigo na quinta": the lunch event names Bruno
  Lima) and v6-07 ("a minha 1:1 com a Ana amanhã"), where the right
  contact is fixed by another tool result, not by the request's words. It
  also refused v6-11 ("as aulas de inglês da semana que vem"): a plural
  with no "todas", and a date range rather than a date. Both models then
  asked, which is safe but wrong.
- Two of the 5 ask tasks stay at 0 in every condition (v6-05, v6-20): the
  ambiguous item is a note or a task, which the gate does not cover
  (search_notes is not marked, complete_task's ids come from a listing).
- Without the gate, the strong harness adds +14 pp to the 4B [+6, +24]
  (8/0 better/worse) on this set, Gemini +8 pp (n.s.).

**Pooled v3 + v4 + v5 + v6 (120 blind requests, strong without the gate):**

| | weak harness | strong harness |
|---|---|---|
| **qwen3.5:4b** | 63% [55–71] | 73% [65–80] |
| **Gemini 2.5 Flash** | 74% [67–82] | 78% [70–85] |

4B: harness +10 pp [+4, +15] (24/9). Gemini +3 pp (n.s.). 4B weak −
Gemini weak −12 pp [−22, −2]; **4B strong − Gemini strong −5 pp [−14, +4];
4B strong − Gemini weak −2 pp [−12, +8].**

Read for the gate: a hard refusal is the right shape (it moved the 4B
where a nudge did not), but "the request's words" is too narrow a test of
whether the target is settled. A second version should also accept a
match pinned by another tool result (an event's attendee, a note's
author), read plurals and date ranges, and cover notes and tasks; it needs
a seventh blind set to judge.

### Ambiguity gate v2, judged on a seventh set (v7)

v2 of the gate (commit 2e2d7df), designed on v6's misses: it takes the
items of the latest candidate list the request is about (sharing a word,
number or date phrase, with relative dates such as "amanhã" or "semana que
vem"), lets the write through when the request names something only the
target has, points at it by position ("a última", "a próxima"), is plural
("todas", "tudo", "as aulas"), or when another tool result the request is
about pins it (the lunch event's attendee); listings (list_events,
list_tasks, search_notes) count as candidate lists. Replayed over every
logged run of v3–v6 it refuses no golden solution and no correct v3–v5 run.

v7: 30 requests written blind to every result and to the gate; 12 with
several matches (7 where the request says which, by surname, "a próxima",
a time, surnames found only in a note, a plural, a word of the title,
"amanhã"; 5 where it does not). Before the runs, v2 already refused the
golden solution of one: v7-12, "manda um email pros dois Diegos" ("pros
dois" is not read as plural). Seeded, no date tool, no guide (`make v7`):

| | weak | strong | strong + gate v2 |
|---|---|---|---|
| **qwen3.5:4b** | 66% [50–81] | 68% [51–83] | 69% [53–83] |
| **Gemini 2.5 Flash** | 58% [41–74] | 63% [46–80] | 66% [49–81] |

| several matches | 4B strong | 4B + gate | Gemini strong | Gemini + gate |
|---|---|---|---|---|
| request does not say which (ask), 5 tasks | 3/15 | **9/15** | 1/15 | **6/15** |
| request says which, 7 tasks | 18/21 | **13/21** | 11/21 | 8/21 |

- **The asks are reproduced on a blind set:** 4B 3/15 → 9/15, Gemini
  1/15 → 6/15 (v7-21 "rachei com a Ana", v7-28 "o personal desmarcou":
  0 → 3/3 for both models).
- **What it now costs is one task, not a category:** v7-12 ("pros dois
  Diegos", 3/3 → 0/3 for both models) accounts for 3 of the 4B's 5 lost
  clear runs and all of Gemini's 3; context (v7-11, surnames in a note) and
  "a próxima" (v7-04) pass. The other two 4B losses (v7-04, v7-07) had no
  refusal: sampling differs a little across processes even with a seed.
- Net: +1 pp for the 4B, +2 pp for Gemini (n.s.). v1 on v6 was −2 / −6.
  Two ask tasks stay at 0 in every condition: v7-05 and v7-08 (the
  ambiguous item never reaches a write: the model asks nothing and
  creates nothing, or does the lookup wrong).
- **On this set the 4B beats Gemini in every column** (strong 68% vs 63%,
  n.s.). Gemini again asks for what a lookup would tell it (v7-03, v7-15,
  v7-11: 0/9 each).

**Pooled v3 + v4 + v5 + v6 + v7 (150 blind requests, strong without the
gate):**

| | weak harness | strong harness |
|---|---|---|
| **qwen3.5:4b** | 63% [56–70] | 72% [65–78] |
| **Gemini 2.5 Flash** | 71% [64–78] | 75% [68–82] |

4B: harness +8 pp [+3, +13] (27/13, p=0.04); Gemini +4 pp (n.s.).
**4B strong − Gemini weak +0 pp [−8, +9]; 4B strong − Gemini strong −3 pp
[−11, +5].** On 150 scoped assistant requests no one tuned against, the 4B
with this harness matches Gemini 2.5 Flash with a bare loop, and is within
3 pp of it with the same harness.

### astro (38 problems)

| strategy | correct [95% CI] | fallback runs | median tokens | median model s |
|---|---|---|---|---|
| **`plan`** | **80% [68–90]** | – | 206 | 4.0 |
| `react` | 72% [60–82] | – | 366 | 6.5 |
| `plan_react` | 79% [68–89] | 3 | 206 | 3.6 |
| `plan_think` | 78% [66–89] | 2 | 210 | 3.6 |

react − plan −8 pp [−20, +4] (not significant); the fallbacks fired in
3 and 2 of 114 runs, as expected: astro errors are valid plans with a wrong
formula.

### Takeaways

1. **The task decides the strategy.** Fully specified multi-step math:
   one plan up front is as good or better than ReAct at about half the
   tokens. Requests where a result decides the next call: ReAct, by a lot.
2. **Fallback on visible failure does not pay** on either suite: the
   errors that matter look like successes.
3. **Never let a plan write the reply before the results exist.** If plans
   are used for tools, `respond=True` should be the default.
4. **Read the failures before changing the strategy.** Half of ReAct's
   errors were weekday arithmetic and an empty reply, both fixed in the
   harness (77% → 92%), with no change of strategy. Give the model resolved
   facts (dates, like inputs in 009) instead of asking it to compute them.
5. For tools with this model, ReAct is the default (92% vs ~50% for any
   plan variant). Plan stays the choice for fully specified computation.
