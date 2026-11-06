# 009 — Does decomposition substitute for knowledge?

## The question

008 found that **plan-then-execute** (the model writes a program of
calculator expressions; the harness runs it) beats the monolithic ReAct solve
on hard multi-step problems: 18/18 vs 56–67% in the 2026-11-05 quick re-run
(`../RERUN-2026-11-05.md`). But 008 held knowledge fixed at **oracle**: both
arms were handed the exactly-right formula cards. The project's thesis is
about a small model *without* that crutch. So:

1. **Does decomposition still help when the model has no cards?** Or does the
   plan just faithfully execute the wrong formula?
2. **Does BM25 retrieval over a formula library stand in for the oracle?**
   And does decomposition use imperfect retrieval better than mono?
3. **How much of 008's win is the strategy, and how much is the inputs?**
   008's `decomp` received the problem's structured `given` values as named
   variables (`start_altitude_m = 400000.0`). `mono` had to read every number
   out of the statement.

## Conditions

| Condition | strategy | knowledge | `given` as variables |
|---|---|---|---|
| `mono_none` | mono | none (calculator only, = C2) | no |
| `decomp_none` | decomp | none | yes |
| `mono_rag` | mono | BM25 top-5 | no |
| `decomp_rag` | decomp | BM25 top-5 | yes |
| `mono_oracle` *(not re-run by default)* | mono | oracle (= 008 `mono`) | no |
| `decomp_oracle` | decomp | oracle (= 008 `decomp`) | yes |
| `decomp_oracle_nogiven` | decomp | oracle | **no** |

`mono` and `decomp` are 008's two strategies, with the same model, budgets and
config. `mono_oracle` is exactly 008's `mono`, so it is compared against
008's `make run` instead of being re-run.

**Retrieval** (`lib/retrieve.py`) is stdlib Okapi BM25. The query is the
problem statement, and the corpus is every distinct oracle card in the
dataset (39 cards from 38 problems). Retrieved cards are shown under a header
that says *some may not apply*; the oracle header says *they are correct*.
This is **closed-pool** retrieval: the right cards are always in the corpus,
so it is an upper bound on "RAG over a formula reference". Each run records
`rag_recall`, the fraction of the problem's oracle cards that were in the
top-k. That separates "retrieval missed" from "retrieved but misused". On
the five `make run` problems, recall@5 is 25–75%. The building blocks
(vis-viva, circular speed) share almost no words with a statement such as
"Hohmann transfer to GEO".

## Problems

008's set, for comparability: `astro-028` (bi-elliptic), `astro-031`
(combined plane change), `astro-014` (small Hohmann), `astro-005` and
`astro-035` (`make run` only). All are multi-step. `astro-014`, `-028` and `-031` are
labelled `knowledge=absent`, which is where knowledge should matter.
`astro-005` is `present` and `astro-035` is unlabelled.

## Reading it (`summary.md`)

- `decomp_none` ≈ `mono_none` ≈ low: decomposition is a **knowledge
  amplifier**, not a substitute. It composes known formulas well and cannot
  invent missing ones.
- `decomp_rag` > `mono_rag`: the plan step uses partial retrieval better,
  for example by filling in vis-viva from memory around a retrieved Hohmann
  card.
- `decomp_oracle_nogiven` ≪ `decomp_oracle`: part of 008's win was
  **pre-extracted inputs**, not decomposition. The 008 headline should be
  restated with that caveat.
- Also note: `decomp`'s FINAL_ANSWER is written with the expected SI unit,
  because the plan's last value is SI by construction. A mono solve can still
  lose on units, although scoring converts units it recognises.

## Run

```bash
make smoke      # stub, no model
make quick      # 3 problems × 6 conditions × N=2 (~1–1.5 h on an RTX 3060)
make run        # 5 problems × 6 conditions × N=3 (~3–3.5 h)
python -m lib.stats 009-decomposition-vs-knowledge/results/latest/runs.jsonl decomp_rag mono_rag
```

## Harness-core conditions (`make harness`)

`harness_none`, `harness_rag`, `harness_oracle`, `harness_oracle_nogiven`,
`harness_oracle_think`, `harness_rag_extract`, `harness_oracle_extract`,
`harness_raghop_extract` and `harness_select_extract` solve with the product harness core (`../../harness`)
instead of `lib.decompose`. The strategy is the same, plan-then-execute, with
four changes aimed at 009's remaining decomp failures:

- the plan is JSON constrained by a schema (Ollama `format`), not text to scrape;
- the plan is validated statically before it runs: undefined names
  (`v_t1`), invented constants (`mu_eff`), forward references, unknown
  functions, too many steps;
- each problem goes back to the model for a bounded repair (`max_repairs: 2`)
  instead of failing the run;
- the answer is the step the plan names, not "the last step".

`harness_*_extract` withhold `given`, like the `_nogiven` arms, but turn on
input extraction (`harness/extract.py`). One extra call copies each number
with its unit as written, and the harness converts it to SI and names it.
This targets the no-given failures of the first harness run, where "400 km"
became `400` or `40000`.

`harness_raghop_extract` and `harness_select_extract` are
`harness_rag_extract` with two other retrievers (`harness/knowledge.py`), over
the same 39-card pool (37 distinct equations) and the same `top_k: 5`:

- `rag_hop`, deterministic: 3 BM25 seeds, then the cards that compute the
  seeds' inputs (`v_c1 = circular speed at r_1 [m/s]` → the card whose output
  is a speed in m/s and best matches "circular speed"), then BM25 up to k.
- `select`: one model call (thinking off) reads the catalogue (name,
  equation, when) and returns up to k names, `enum`-constrained. It runs per
  run, and its tokens and latency count in the run's totals.

Offline recall over all 38 problems, oracle cards among the 5 shown (by
equation, so the dropped duplicate `vis-viva`/`orbital-speed-from-energy` counts):
BM25 79% (20/38 complete), `rag_hop` 83% (24/38). The hop gains on the
transfer problems (astro-028 25→75%, astro-031 33→67%) and loses on some
others where it displaces a BM25 hit (astro-005 75→50%). "Transfer-ellipse
speed" → `vis-viva` stays out of lexical reach, which is what `select` is
for. Its recall needs the model, so it is measured in the run.
Records add `rag_recall_eq` (all three retrievers) and `select_picked`,
`select_fallback`, `select_error`.

Plan thinking is **off** (`harness:` in `config.yaml`), the product default,
because thinking costs 2–4 min per answer. `harness_oracle_think` turns it on,
for the like-for-like comparison with `decomp_oracle`. The prompt wording also
differs from `lib.decompose`'s: it is domain-neutral, and the units note sits in
`lib/harness_bridge.py`. So `harness_* − decomp_*` measures the whole harness
change, not validation alone. Records add `n_repairs`, `repair_issues`,
`n_model_calls` and `peak_context_tokens`. Not part of `make run`.

### Results: harness, all 38 problems, N=3 (2026-11-05)

Runs `results/2026-11-05T21-39-05` (9 think-off conditions, 1026 runs) and
`harness_oracle_think` in `results/2026-11-05T22-43-21` (astro-001–033; a
Windows Update restart stopped it there) plus `results/2026-11-06T02-08-22`
(astro-034–038).
qwen3.5:4b, thinking off unless noted. Latency is model time per answer.

| condition | knowledge | inputs | correct | problems 3/3 | recall (eq.) | median s |
|---|---|---|---|---|---|---|
| `harness_none` | none | given | 32% | 4/38 | – | 2.4 |
| `harness_rag` | BM25 | given | 75% | 24/38 | 79% | 2.3 |
| `harness_oracle` | oracle | given | 87% | 33/38 | – | 2.1 |
| `harness_oracle_nogiven` | oracle | none | 76% | 27/38 | – | 2.5 |
| `harness_oracle_extract` | oracle | extracted | 82% | 26/38 | – | 3.4 |
| `harness_rag_extract` | BM25 | extracted | 65% | 19/38 | 79% | 4.0 |
| `harness_raghop_extract` | BM25 + hop | extracted | 70% | 20/38 | 83% | 3.9 |
| `harness_select_extract` | model pick | extracted | 81% | 27/38 | 93% | 4.0 |
| `harness_selecthop_extract` | model pick + hop | extracted | 82% | 24/38 | 95% | 3.7 |
| `harness_oracle_think` | oracle | given, plan thinking on | 99% (113/114) | 37/38 | – | 50.1 |

- **Model selection closes most of the retrieval gap.** `select` − BM25 is
  +16 pp [+3, +30] by problem (13 better / 7 worse), and it lands 2 pp under
  the oracle cards. On the 5 hard transfer problems alone it had looked
  worse (7/15 vs 9/15): 5 problems were not enough to call it.
- **The deterministic hop is a small, not significant gain** (+5 pp
  [−7, +18]). Adding it after the model's pick changes little (+1 pp).
- **Thinking still buys reliability**, 87% → 99% with the oracle cards, at
  ~24× the time (2 s → 50 s) and ~25× the tokens.
- **Extraction vs `given`:** with oracle cards, `given` 87%, extracted 82%,
  none 76%. Extraction recovers about half of what withholding `given` costs.
  With BM25 cards, extraction is 10 pp under `given` (65% vs 75%).
