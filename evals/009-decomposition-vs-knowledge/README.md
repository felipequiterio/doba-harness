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
