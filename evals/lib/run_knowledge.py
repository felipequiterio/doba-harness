"""
run_knowledge — orchestrator for eval 009 (does decomposition substitute for
knowledge?).

008 held knowledge constant (oracle cards in both arms) and found the
plan-then-execute strategy beats the monolithic solve. 009 crosses the two
axes the thesis cares about:

    knowledge   none (C2-style, calculator only)
                rag  (BM25 top-k over the dataset's whole card pool — lib.retrieve)
                rag_hop (harness.knowledge: BM25 seeds + a hop to the cards
                     that compute their inputs; same pool, same k)
                select  (harness.knowledge: the model picks ≤ k cards from the
                     pool's catalogue; harness conditions only)
                select_hop (select, then the free slots go to the picked
                     cards' dependencies, as in rag_hop)
                oracle (the exactly-right cards, as in 008)
    strategy    mono   (ReAct loop, thinking ON — 008's `mono`)
                decomp (plan of expressions → deterministic execution — 008's `decomp`)

plus one control for a confound 008 left in: `decomp` receives the problem's
structured `given` values as named variables, while `mono` must read every
number out of the statement. `decomp_oracle_nogiven` withholds them.

Conditions (strategy_knowledge):

    mono_none      decomp_none
    mono_rag       decomp_rag
    mono_oracle    decomp_oracle      decomp_oracle_nogiven

`mono_oracle` is 008's `mono` (same config); `make run` skips it by default
and the README compares against 008's run instead. Pass --conditions to add it.

`harness_*` conditions solve with the product harness core (`../harness`:
structured-output plan → static validation → execution → bounded repair)
instead of `lib.decompose`. Plan thinking follows the config's `harness:`
section (off by default); `harness_oracle_think` forces it on, for a
like-for-like comparison with `decomp_oracle`. `harness_*_extract` withhold
`given` and let the harness extract the inputs instead (harness.extract:
the model copies numbers with units, the harness converts to SI). Not in the default set:
`make harness` runs them. `harness_raghop_extract` and `harness_select_extract`
are `harness_rag_extract` with the two other retrievers; `select` is one more
model call per run, counted in the run's tokens and latency.

Run:
    cd evals && uv run python -m lib.run_knowledge --config 009-decomposition-vs-knowledge/config.yaml \\
        --problems astro-028,astro-031,astro-014 --n-runs 2
"""

from __future__ import annotations

import argparse
import json
import statistics as st
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

from . import harness_bridge
from . import run as runlib
from . import stats
from .conditions import _oracle_block, run_condition
from .decompose import solve_decomposed
from .models import make_client
from .retrieve import BM25, card_pool, recall
from .run_decompose import _stub
from .run_log import write_run_log
from .scoring import score_answer

# condition -> (strategy, knowledge, use_given)
CONDITIONS: dict[str, tuple[str, str, bool]] = {
    "mono_none": ("mono", "none", False),
    "decomp_none": ("decomp", "none", True),
    "mono_rag": ("mono", "rag", False),
    "decomp_rag": ("decomp", "rag", True),
    "mono_oracle": ("mono", "oracle", False),
    "decomp_oracle": ("decomp", "oracle", True),
    "decomp_oracle_nogiven": ("decomp", "oracle", False),
    "harness_none": ("harness", "none", True),
    "harness_rag": ("harness", "rag", True),
    "harness_oracle": ("harness", "oracle", True),
    "harness_oracle_nogiven": ("harness", "oracle", False),
    "harness_oracle_think": ("harness_think", "oracle", True),
    "harness_rag_extract": ("harness_extract", "rag", False),
    "harness_oracle_extract": ("harness_extract", "oracle", False),
    "harness_raghop_extract": ("harness_extract", "rag_hop", False),
    "harness_select_extract": ("harness_extract", "select", False),
    "harness_selecthop_extract": ("harness_extract", "select_hop", False),
}
RAG_KNOWLEDGE = ("rag", "rag_hop", "select", "select_hop")
SELECT_KNOWLEDGE = ("select", "select_hop")
HARNESS_CONDS = [c for c, (s, _, _) in CONDITIONS.items() if s.startswith("harness")]
DEFAULT_CONDS = ["mono_none", "decomp_none", "mono_rag", "decomp_rag",
                 "decomp_oracle", "decomp_oracle_nogiven"]

RAG_HEADER = ("REFERENCE FORMULAS (retrieved from a formula library; "
              "some may not apply to this problem):")

# Paired comparisons the summary reports, (A, B, what A − B isolates).
COMPARISONS = [
    ("decomp_none", "mono_none", "strategy, no knowledge"),
    ("decomp_rag", "mono_rag", "strategy, retrieved knowledge"),
    ("decomp_oracle", "mono_oracle", "strategy, oracle knowledge (= 008)"),
    ("mono_rag", "mono_none", "retrieval, mono"),
    ("decomp_rag", "decomp_none", "retrieval, decomp"),
    ("decomp_oracle", "decomp_rag", "oracle over retrieval, decomp"),
    ("decomp_oracle", "decomp_oracle_nogiven", "pre-extracted `given` values"),
    ("harness_none", "decomp_none", "harness core over decomp, no knowledge"),
    ("harness_rag", "decomp_rag", "harness core over decomp, retrieved knowledge"),
    ("harness_oracle", "decomp_oracle", "harness core (think off) over decomp (think on), oracle"),
    ("harness_oracle_think", "decomp_oracle", "harness core over decomp, both thinking, oracle"),
    ("harness_oracle", "harness_oracle_think", "plan thinking off vs on, harness"),
    ("harness_oracle_nogiven", "decomp_oracle_nogiven", "harness core over decomp, no `given`"),
    ("harness_oracle_extract", "harness_oracle_nogiven", "input extraction, no `given`, oracle"),
    ("harness_oracle", "harness_oracle_extract", "`given` over extracted inputs, oracle"),
    ("harness_rag_extract", "decomp_rag", "harness+extraction (no `given`) over decomp (given), rag"),
    ("harness_raghop_extract", "harness_rag_extract", "dependency hop over BM25, harness+extraction"),
    ("harness_select_extract", "harness_rag_extract", "model card selection over BM25, harness+extraction"),
    ("harness_oracle_extract", "harness_select_extract", "oracle over model selection, harness+extraction"),
    ("harness_selecthop_extract", "harness_select_extract", "dependency fill after model selection"),
    ("harness_selecthop_extract", "harness_raghop_extract", "model selection + hop over hop alone"),
]


def _knowledge_cards(problem: dict[str, Any], knowledge: str, retriever: BM25,
                     k: int, library: Any = None,
                     seeds: int = 3) -> tuple[list[dict[str, Any]], Optional[str]]:
    """Cards to show for this knowledge level, and the header to show them
    under. `select` picks per run (a model call), so here it has none yet."""
    if knowledge == "none":
        return [], None
    if knowledge == "oracle":
        return list(problem.get("oracle_cards") or []), None
    if knowledge == "rag":
        return retriever.top_k(problem["statement"], k), RAG_HEADER
    if knowledge == "rag_hop":
        return library.retrieve(problem["statement"], k, seeds=seeds), RAG_HEADER
    if knowledge in SELECT_KNOWLEDGE:
        return [], RAG_HEADER
    raise ValueError(knowledge)


def _summarize(records: list[dict[str, Any]]) -> str:
    conds = [c for c in CONDITIONS if any(r["condition"] == c for r in records)]
    L = ["# Eval 009 — does decomposition substitute for knowledge?", "",
         f"Records: {len(records)} · CIs are a cluster bootstrap over problems (lib.stats).", ""]

    L += ["## Answer-correctness by condition", "",
          "| Condition | strategy | knowledge | given | answer correct [95% CI] | median completion tok | n |",
          "|---|---|---|---|---|---|---|"]
    for c in conds:
        rs = [r for r in records if r["condition"] == c]
        s, k, g = CONDITIONS[c]
        ci = stats.rate_ci(rs)
        tok = st.median(r["completion_tokens"] for r in rs)
        L.append(f"| {c} | {s} | {k} | {'yes' if g else 'no'} | {ci.fmt()} | {tok:.0f} | {len(rs)} |")
    L.append("")

    for kn in RAG_KNOWLEDGE:
        rag = [r for r in records if r.get("knowledge") == kn]
        if rag:
            eq = [r["rag_recall_eq"] for r in rag if "rag_recall_eq" in r]
            L.append(f"- **Retrieval recall, {kn}** (oracle cards among the cards shown): mean "
                     f"{100 * st.mean(r['rag_recall'] for r in rag):.0f}% by name"
                     + (f", {100 * st.mean(eq):.0f}% by equation" if eq else "")
                     + f", over {len(rag)} runs.")
    if any(r.get("knowledge") in RAG_KNOWLEDGE for r in records):
        L.append("")

    L += ["## Paired comparisons (by problem)", ""]
    any_cmp = False
    for a, b, what in COMPARISONS:
        if a in conds and b in conds:
            any_cmp = True
            L.append(f"- *{what}* — {stats.paired(records, a, b).fmt()}")
    if not any_cmp:
        L.append("- (no condition pairs in this run)")
    L.append("")

    L += ["## Per-problem answer-correctness", "",
          "| Problem | know | rag recall | " + " | ".join(conds) + " |",
          "|---|---|---|" + "---|" * len(conds)]
    per: dict[str, dict[str, list[bool]]] = defaultdict(lambda: defaultdict(list))
    for r in records:
        per[r["id"]][r["condition"]].append(bool(r["answer_correct"]))
    for pid in sorted(per):
        kl = next((r["knowledge_label"] for r in records if r["id"] == pid), None)
        rr = next((r["rag_recall"] for r in records
                   if r["id"] == pid and r.get("knowledge") == "rag"), None)
        cells = [(f"{100 * sum(per[pid][c]) / len(per[pid][c]):.0f}%" if per[pid][c] else "–") for c in conds]
        L.append(f"| {pid} | {kl} | {'–' if rr is None else f'{100 * rr:.0f}%'} | " + " | ".join(cells) + " |")
    L.append("")
    return "\n".join(L)


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Eval 009 — decomposition × knowledge.")
    ap.add_argument("--config", required=True)
    ap.add_argument("--problems", default=None)
    ap.add_argument("--n-runs", type=int, default=None)
    ap.add_argument("--conditions", default=None, help=f"comma list from {list(CONDITIONS)}")
    ap.add_argument("--stub", action="store_true")
    ap.add_argument("--no-logs", action="store_true")
    args = ap.parse_args(argv)

    cfg = runlib._load_config(Path(args.config))
    problems_all = runlib._load_dataset(cfg)
    constants = runlib._load_dataset_constants(cfg)

    conditions = ([c.strip() for c in args.conditions.split(",")] if args.conditions else list(DEFAULT_CONDS))
    unknown = [c for c in conditions if c not in CONDITIONS]
    if unknown:
        raise SystemExit(f"unknown conditions: {unknown}")
    n_runs = args.n_runs if args.n_runs is not None else cfg.get("n_runs", 3)
    wanted = ({p.strip() for p in args.problems.split(",")} if args.problems else None)
    problems = [p for p in problems_all if (wanted is None or p["id"] in wanted) and p.get("oracle_cards")]
    if not problems:
        raise SystemExit("no problems with oracle_cards matched")

    rcfg = cfg.get("retrieval") or {}
    top_k = int(rcfg.get("top_k", 5))
    pool = card_pool(problems_all)                 # corpus = the WHOLE dataset's cards
    retriever = BM25(pool)
    library = harness_bridge.CardLibrary(pool)     # rag_hop / select (equations de-duplicated)
    pool_by_name = {c["name"]: c for c in pool}
    hop_seeds = int(rcfg.get("hop_seeds", 3))

    local = cfg["local_model"]
    model_name = local["model_name"]
    provider = (local.get("provider") or "ollama").lower()
    mono_dt = bool(local.get("disable_thinking", False))
    dcfg = cfg.get("decompose") or {}
    plan_dt = bool(dcfg.get("plan_disable_thinking", False))
    solve_max = local.get("max_tokens")
    plan_max = dcfg.get("plan_max_tokens") or solve_max
    max_compl = cfg.get("max_completion_tokens")
    temperature = cfg.get("temperature", 0.2)

    run_dir = runlib._make_run_dir(cfg, runlib._make_run_id())
    out_path = run_dir / "runs.jsonl"
    logs_dir = None if args.no_logs else (run_dir / "logs")
    if logs_dir:
        logs_dir.mkdir(parents=True, exist_ok=True)

    hcfg = cfg.get("harness") or {}
    hmodel = None
    if not args.stub and any(c in HARNESS_CONDS for c in conditions):
        hmodel = harness_bridge.model_from_cfg(local)

    client = None if args.stub else make_client(local)
    if client is not None and hasattr(client, "warmup"):
        w = client.warmup(model_name)
        print(f"warmup: {model_name} loaded in {w.get('latency_s', '?')}s" if w.get("loaded")
              else f"warmup: skipped ({w.get('error')})")

    print(f"eval 009 — decomposition × knowledge · {len(problems)} problems × "
          f"{len(conditions)} conditions × N={n_runs} · rag top_k={top_k} over {len(retriever.cards)} cards "
          f"({len(library)} distinct equations)")
    print(f"run dir: {run_dir}")
    print("-" * 78)

    records: list[dict[str, Any]] = []
    total = len(problems) * len(conditions) * n_runs
    cell = 0
    t0 = time.monotonic()
    name = "stub" if args.stub else model_name
    with out_path.open("a") as fh:
        try:
            for problem in problems:
                tol = problem.get("tolerance_rel", cfg.get("default_tolerance_rel", 0.01))
                exp_v, exp_u = problem["expected"]["value"], problem["expected"]["unit"]
                for condition in conditions:
                    strategy, knowledge, use_given = CONDITIONS[condition]
                    if knowledge in SELECT_KNOWLEDGE and not strategy.startswith("harness"):
                        raise SystemExit(f"{condition}: `select` needs a harness strategy")
                    cards, header = _knowledge_cards(problem, knowledge, retriever, top_k, library, hop_seeds)
                    shown = {**problem, "oracle_cards": cards}   # what this condition is shown
                    for run_idx in range(n_runs):
                        cell += 1
                        solver = _stub(problem) if args.stub else client
                        hsolver = harness_bridge.stub_model(problem) if args.stub else hmodel
                        htrace = harness_bridge.Trace()
                        sel = None
                        if knowledge in SELECT_KNOWLEDGE:
                            sel = harness_bridge.select(hsolver, problem, library, k=top_k, rcfg=rcfg,
                                                        temperature=temperature, trace=htrace,
                                                        expand=knowledge == "select_hop")
                            cards = sel.cards
                            shown = {**problem, "oracle_cards": cards}
                        rec: dict[str, Any] = {
                            "id": problem["id"], "topic": problem["topic"], "structure": problem["structure"],
                            "knowledge_label": problem.get("knowledge_label"),
                            "condition": condition, "strategy": strategy, "knowledge": knowledge,
                            "use_given": use_given, "run_idx": run_idx, "model": name,
                            "cards_shown": [c["name"] for c in cards],
                        }
                        if knowledge in RAG_KNOWLEDGE:
                            oracle = problem.get("oracle_cards") or []
                            rec["rag_recall"] = recall(cards, oracle)
                            rec["rag_recall_eq"] = harness_bridge.card_recall(cards, oracle, pool_by_name)
                        if sel is not None:
                            rec.update({"select_picked": sel.picked, "select_fallback": sel.fallback,
                                        "select_added": sel.added, "select_error": sel.error})

                        if strategy == "mono":
                            run = run_condition(
                                client=solver, model_name=name, problem=shown,
                                condition=("C3" if cards else "C2"), temperature=temperature,
                                max_tool_turns=cfg.get("max_tool_turns", 12),
                                max_total_turns=cfg.get("max_total_turns", 24),
                                max_tokens=solve_max, disable_thinking=mono_dt,
                                calculator_extras=constants, max_total_completion_tokens=max_compl,
                                cards_header=header)
                            score = score_answer(run.final_text, expected_value=exp_v, expected_unit=exp_u,
                                                 tolerance_rel=tol, full_trace=run.answer_trace)
                            rec.update({"completion_tokens": run.completion_tokens,
                                        "n_tool_calls": run.n_tool_calls,
                                        "stopped_reason": run.stopped_reason,
                                        "peak_context_tokens": run.peak_context_tokens})
                            if logs_dir is not None:
                                write_run_log(logs_dir=logs_dir, problem=shown, condition=condition,
                                              run_idx=run_idx, model_name=name,
                                              provider=("stub" if args.stub else provider),
                                              temperature=temperature, max_tokens=solve_max,
                                              run=run, score=score)
                        elif strategy.startswith("harness"):
                            res = harness_bridge.solve(
                                hsolver, problem, reference=_oracle_block(shown, header),
                                constants=constants, use_given=use_given, trace=htrace,
                                config=harness_bridge.program_config(
                                    hcfg, think=True if strategy == "harness_think" else None,
                                    temperature=temperature,
                                    extract=strategy == "harness_extract"))
                            final_text, fields = harness_bridge.record_fields(res, exp_u)
                            score = score_answer(final_text, expected_value=exp_v, expected_unit=exp_u,
                                                 tolerance_rel=tol, full_trace=res.render())
                            rec.update(fields)
                            if logs_dir is not None:
                                (logs_dir / f"{problem['id']}__{condition}__run{run_idx}.log").write_text(
                                    f"PROBLEM {problem['id']} · expected {problem['expected']}\n"
                                    f"condition={condition} cards={rec['cards_shown']}\n"
                                    f"answer_correct={score.answer_correct} final={res.value} "
                                    f"status={res.status} repairs={res.n_repairs} "
                                    f"tok={rec['completion_tokens']}\n\n" + res.render()
                                    + "\n\nTRACE:\n" + json.dumps(res.trace.to_dict(), indent=1))
                        else:
                            dr = solve_decomposed(
                                client=solver, model_name=name, problem=problem,
                                cards_block=_oracle_block(shown, header),
                                expected_unit=exp_u, calculator_extras=constants,
                                temperature=temperature, plan_max_tokens=plan_max,
                                plan_disable_thinking=plan_dt, max_steps=dcfg.get("max_steps", 32),
                                use_given=use_given,
                                # retrieved cards carry their own "may not apply" header
                                **({"cards_prefix": ""} if header else {}))
                            score = score_answer(dr.final_text, expected_value=exp_v, expected_unit=exp_u,
                                                 tolerance_rel=tol, full_trace=dr.full_trace)
                            rec.update({"completion_tokens": dr.completion_tokens,
                                        "n_tool_calls": dr.n_tool_calls,
                                        "stopped_reason": dr.stopped_reason, "plan_ok": dr.plan_ok,
                                        "n_steps": dr.n_steps, "n_planned": dr.n_planned, "plan": dr.plan,
                                        "leaf_values": [{"id": s.id, "name": s.compute, "expr": s.expr,
                                                         "value": s.value, "error": s.error}
                                                        for s in dr.leaves],
                                        "final_value": dr.final_value})
                            if logs_dir is not None:
                                (logs_dir / f"{problem['id']}__{condition}__run{run_idx}.log").write_text(
                                    f"PROBLEM {problem['id']} · expected {problem['expected']}\n"
                                    f"condition={condition} cards={rec['cards_shown']}\n"
                                    f"answer_correct={score.answer_correct} final={dr.final_value} "
                                    f"stopped={dr.stopped_reason} steps={dr.n_steps} "
                                    f"tok={dr.completion_tokens}\n\n" + dr.full_trace)
                        rec.update(score.to_dict())
                        fh.write(json.dumps(rec) + "\n"); fh.flush()
                        records.append(rec)
                        mark = "✓" if score.answer_correct else "✗"
                        extra = f"  recall={rec['rag_recall_eq']:.2f}" if "rag_recall_eq" in rec else ""
                        print(f"[{cell:>3}/{total}] {problem['id']:<10} {condition:<22} r{run_idx} {mark}  "
                              f"tok={rec['completion_tokens']:>6}  stop={rec['stopped_reason']}{extra}",
                              flush=True)
        finally:
            if client is not None and hasattr(client, "close"):
                client.close()

    (run_dir / "summary.md").write_text(_summarize(records))
    runlib._update_latest_symlink(runlib._runs_root(cfg), run_dir)
    print("-" * 78)
    print(f"wrote {len(records)} runs in {time.monotonic() - t0:.1f}s -> {out_path}")
    print()
    print(_summarize(records))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
