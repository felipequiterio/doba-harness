"""
run_strategies — orchestrator for eval 010 (ReAct vs plan-and-execute vs both).

Strategies from the harness core, on two suites:

    plan        write the whole plan, validate, run, repair
    react       one round of tool calls at a time (run_agent)
    plan_react  plan; on a visible failure, ReAct with what the plan did
    plan_think  plan; on a visible failure, plan again with thinking on
    plan_respond  (assistant only) plan; the reply is written after the steps run
    adaptive    (assistant only) plan_respond, and a plan may stop at
                "more": true to see results before planning the rest

    astro       eval 009's 38 astrodynamics problems: fully specified up front,
                calculator only. Cards picked by the model (009's best
                retriever, `select`), inputs extracted from the statement.
                harness.strategies.solve_numeric.
    assistant   30 personal-assistant requests over a fake world (lib.assistant_world:
                calendar, contacts, notes, files, email, weather, to-dos + 5
                distractor tools). 17 of them depend on what a tool returns
                (`observe: true`): a condition, a lookup by content, a loop.
                harness.toolstrategies.solve_tools.

Thinking is off everywhere except plan_think's fallback stage. A condition is
`<suite>_<strategy>` (astro_plan, assistant_react, ...).

Run:
    cd evals && uv run python -m lib.run_strategies --config 010-strategies/config.yaml --stub
    cd evals && uv run python -m lib.run_strategies --config 010-strategies/config.yaml \\
        --suites assistant --strategies plan,react --n-runs 1
    cd evals && uv run python -m lib.run_strategies --summarize results/A results/B   # merge runs
"""

from __future__ import annotations

import argparse
import json
import statistics as st
import time
from datetime import date
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

from harness import AmbiguityGate, Reply, ScriptedModel, ToolCall, Trace, calendar_note, did_what_it_said, looked_up
from harness.program import ProgramConfig
from harness.react import ReactConfig
from harness.strategies import STRATEGIES as NUMERIC_STRATEGIES, solve_numeric
from harness.toolplan import ToolPlanConfig
from harness.toolstrategies import STRATEGIES as TOOL_STRATEGIES, solve_tools

from . import assistant_world as world
from . import harness_bridge
from . import run as runlib
from . import stats
from .conditions import _oracle_block
from .retrieve import card_pool
from .run_knowledge import RAG_HEADER
from .scoring import score_answer

SUITES = ("astro", "assistant")
STRATEGIES = NUMERIC_STRATEGIES + tuple(s for s in TOOL_STRATEGIES if s not in NUMERIC_STRATEGIES)
SUITE_STRATEGIES = {"astro": NUMERIC_STRATEGIES, "assistant": TOOL_STRATEGIES}


# --- stubs (wiring smoke, no model) ------------------------------------------

def astro_stub(problem: dict[str, Any]) -> ScriptedModel:
    """Picks the oracle cards, extracts nothing, plans or answers the expected value."""
    v = problem["expected"]["value"]
    inner = harness_bridge.stub_model(problem)

    def reply(messages, kw):
        if kw.get("tools"):
            return Reply(content="", tool_calls=[ToolCall("answer", {"value": v})])
        return inner.chat(messages, **kw)
    return ScriptedModel([reply], name="stub")


def assistant_stub(task: dict[str, Any]) -> ScriptedModel:
    """Replays the task's golden calls: as one plan, or one call per round."""
    calls, answer = task["golden"]["calls"], task["golden"]["answer"]

    def reply(messages, kw):
        fmt = kw.get("format") or {}
        props = fmt.get("properties") or {}
        if "steps" in props:
            steps = [{"name": f"s{i}", "tool": n, "args": a} for i, (n, a) in enumerate(calls, 1)]
            if "Your plan has problems" in messages[-1]["content"]:   # a golden call failed on purpose
                steps = []
            out: dict[str, Any] = {"steps": steps}
            if "more" in props:
                out["more"] = False
            if "answer" in props:
                out["answer"] = answer
            return json.dumps(out)
        n_done = sum(1 for m in messages if m["role"] == "tool")
        if kw.get("tools") and n_done < len(calls):
            name, args = calls[n_done]
            return Reply(content="", tool_calls=[ToolCall(name, args)])
        return answer
    return ScriptedModel([reply], name="stub")


# --- one run per suite ---------------------------------------------------------

def _trace_fields(tr: Trace) -> dict[str, Any]:
    return {"completion_tokens": tr.completion_tokens, "prompt_tokens": tr.prompt_tokens,
            "model_latency_s": round(tr.model_latency_s, 2), "n_model_calls": len(tr.calls),
            "peak_context_tokens": tr.peak_context_tokens,
            "calls_by_role": dict(sorted({c.role: sum(1 for x in tr.calls if x.role == c.role)
                                          for c in tr.calls}.items()))}


def run_astro(model: Any, problem: dict[str, Any], strategy: str, *, acfg: dict[str, Any],
              library: Any, pool: dict[str, Any], constants: dict[str, Any], pcfg: ProgramConfig,
              rcfg: ReactConfig, temperature: float, tol: float) -> tuple[dict[str, Any], str]:
    tr = Trace()
    knowledge = acfg.get("knowledge", "select")
    k = int(acfg.get("top_k", 5))
    rec: dict[str, Any] = {"knowledge": knowledge}
    if knowledge == "select":
        sel = harness_bridge.select(model, problem, library, k=k, rcfg=acfg, temperature=temperature,
                                    trace=tr)
        cards, header = sel.cards, RAG_HEADER
        rec.update({"select_picked": sel.picked, "select_fallback": sel.fallback,
                    "rag_recall_eq": harness_bridge.card_recall(cards, problem["oracle_cards"], pool)})
    elif knowledge == "oracle":
        cards, header = list(problem["oracle_cards"]), None
    elif knowledge == "none":
        cards, header = [], None
    else:
        raise ValueError(f"astro.knowledge must be select | oracle | none, got {knowledge!r}")
    consts = {n: float(v) for n, v in constants.items()
              if isinstance(v, (int, float)) and not isinstance(v, bool)}
    res = solve_numeric(model, problem["statement"], strategy,
                        constants=consts, reference=_oracle_block({**problem, "oracle_cards": cards}, header),
                        notes=[harness_bridge.SI_NOTE], program=pcfg, react=rcfg,
                        extract=bool(acfg.get("extract", True)), trace=tr)
    exp_v, exp_u = problem["expected"]["value"], problem["expected"]["unit"]
    final = f"FINAL_ANSWER: {res.value:.10g} {exp_u}" if res.ok and res.value is not None else f"(harness: {res.status})"
    score = score_answer(final, expected_value=exp_v, expected_unit=exp_u, tolerance_rel=tol,
                         full_trace=final, allow_salvage=False)
    rec.update({"cards_shown": [c["name"] for c in cards], "status": res.status, "final_value": res.value,
                "expected_value": exp_v, "stages": res.stages, "fallback_used": res.fallback_used,
                "plan_status": res.plan.status if res.plan else None,
                "react_answered_by": res.react.answered_by if res.react else None,
                "react_tool_calls": res.react.n_tool_calls if res.react else None,
                "extracted": ([q.si_name for q in res.extraction.quantities] if res.extraction else None),
                "answer_correct": bool(score.answer_correct), **_trace_fields(tr)})
    return rec, res.render()


def run_assistant(model: Any, task: dict[str, Any], strategy: str, *, tcfg: ToolPlanConfig,
                  max_rounds: int, react_max_tokens: int,
                  calendar: bool = False, calculator: bool = False,
                  weak: bool = False, search: str = "literal",
                  dates: bool = False, guide: bool = False,
                  grounding: Optional[bool] = None,
                  empty_nudge: Optional[bool] = None,
                  text_calls: bool = False, ambiguity: bool = False) -> tuple[dict[str, Any], str]:
    """`weak`: the bare-loop baseline -- ReAct with no calendar, no calculator,
    no provenance check and no empty-reply nudge (the "weak harness").
    `grounding` (the provenance check) and `empty_nudge` default to on for the
    strong harness; turning one off ablates that part alone.
    `text_calls`: run tool calls the model wrote as text (harness.textcalls).
    `ambiguity`: refuse a write that picks one of several matches (harness.ambiguity).
    Harness parts, so off in the weak harness.
    `guide`: errors and results that say what to do next (world.registry guide) and
    answer review (harness.review: looked something up, did what it said)."""
    if weak:
        if strategy != "react":
            raise ValueError("the weak harness is ReAct only")
        calendar = calculator = dates = guide = False
        grounding = empty_nudge = text_calls = ambiguity = False
    grounding = True if grounding is None else grounding
    empty_nudge = True if empty_nudge is None else empty_nudge
    w = world.new_world(task.get("world_patch"))
    reg = world.registry(w, calculator=calculator, search=search, dates=dates, guide=guide)
    review = [looked_up(reg.lookup_tools), did_what_it_said(reg.write_tools)] if guide else []
    tr = Trace()
    if calendar:     # harness.dates: resolved weekdays, no date arithmetic for the model
        notes = [calendar_note(date.fromisoformat(world.NOW["date"]), time=world.NOW["time"])]
    else:
        notes = [f"Today is {world.NOW['weekday']} {world.NOW['date']}, {world.NOW['time']}."]
    if calculator:
        notes.append(world.CALC_NOTE)
    if dates:
        notes.append(world.DATES_NOTE)
    res = solve_tools(model, task["request"], reg, strategy, plan=tcfg, max_rounds=max_rounds,
                      react_max_tokens=react_max_tokens, react_grounding=grounding,
                      react_empty_nudges=1 if empty_nudge else 0, react_review=review,
                      react_text_calls=text_calls, react_ambiguity=(AmbiguityGate(task["request"], today=date.fromisoformat(world.NOW["date"]))
                                       if ambiguity else False), notes=notes, trace=tr)
    ok, failed = world.check(task, w, res.answer)
    n_calls = sum(1 for e in tr.events if e["kind"] == "tool")
    if res.plan is not None:
        n_calls += len(res.plan.executed)
    if res.think_plan is not None:
        n_calls += len(res.think_plan.executed)
    rec = {"kind": task["kind"], "observe": task["observe"], "calendar": calendar, "calculator": calculator,
           "harness": "weak" if weak else "strong", "weak_harness": weak, "search": search,
           "date_tool": dates, "guide": guide, "grounding": grounding, "empty_nudge": empty_nudge,
           "text_calls": text_calls, "ambiguity": ambiguity,
           "ambiguity_blocks": sum(1 for e in tr.events if e["kind"] == "ambiguity_block"),
           "text_call_rounds": sum(1 for e in tr.events if e["kind"] == "text_tool_calls"),
           "review_nudges": [e["check"] for e in tr.events if e["kind"] == "review_nudge"],
           "status": res.status, "stages": res.stages,
           "fallback_used": res.fallback_used, "plan_status": res.plan.status if res.plan else None,
           "plan_repairs": res.plan.n_repairs if res.plan else None,
           "plan_segments": res.plan.n_segments if res.plan else None,
           "n_tool_calls": n_calls, "writes": [n for n, _ in w["_writes"]],
           "answer": res.answer, "failed_checks": failed, "answer_correct": ok, **_trace_fields(tr)}
    log = (f"REQUEST: {task['request']}\n\n{res.render()}\n\nWORLD WRITES: {w['_writes']}\n"
           f"OUTBOX: {json.dumps(w['outbox'], ensure_ascii=False)}\nFAILED CHECKS: {failed}\n")
    return rec, log


# --- summary -------------------------------------------------------------------

def _summarize(records: list[dict[str, Any]]) -> str:
    L = ["# Eval 010 — ReAct vs plan-and-execute vs both", "",
         f"Records: {len(records)} · CIs are a cluster bootstrap over problems (lib.stats).", ""]
    for suite in SUITES:
        rs_s = [r for r in records if r["suite"] == suite]
        if not rs_s:
            continue
        present = {r["condition"] for r in rs_s}
        conds = [c for s in STRATEGIES for c in sorted(present)
                 if c == f"{suite}_{s}" or c.startswith(f"{suite}_{s}+")]
        L += [f"## {suite}", "",
              "| condition | correct [95% CI] | fallback runs | median tok | median s | median model calls | n |",
              "|---|---|---|---|---|---|---|"]
        for c in conds:
            rs = [r for r in rs_s if r["condition"] == c]
            ci = stats.rate_ci(rs)
            L.append(f"| {c} | {ci.fmt()} | {sum(r['fallback_used'] for r in rs)} | "
                     f"{st.median(r['completion_tokens'] for r in rs):.0f} | "
                     f"{st.median(r['model_latency_s'] for r in rs):.1f} | "
                     f"{st.median(r['n_model_calls'] for r in rs):.0f} | {len(rs)} |")
        L.append("")
        if suite == "assistant":
            L += ["| condition | observe=false | observe=true |", "|---|---|---|"]
            for c in conds:
                cells = []
                for obs in (False, True):
                    rs = [r for r in rs_s if r["condition"] == c and r["observe"] is obs]
                    cells.append(f"{sum(r['answer_correct'] for r in rs)}/{len(rs)}" if rs else "–")
                L.append(f"| {c} | " + " | ".join(cells) + " |")
            L.append("")
        pairs = [(f"{suite}_{a}", f"{suite}_{b}") for a, b in
                 (("react", "plan"), ("plan_react", "plan"), ("plan_think", "plan"),
                  ("plan_react", "react"), ("plan_think", "plan_react"),
                  ("plan_respond", "plan"), ("adaptive", "plan"), ("adaptive", "plan_respond"),
                  ("adaptive", "react"))]
        # split variants (`+calculator`): the same strategy pairs within a variant,
        # and each variant against its base condition
        sufs = sorted({c[len(c.split("+")[0]):] for c in conds if "+" in c})
        pairs += [(a + x, b + x) for x in sufs for a, b in pairs]
        pairs += [(c, c.split("+")[0]) for c in conds if "+" in c]
        lines = [f"- {a} − {b}: {stats.paired(rs_s, a, b).fmt()}" for a, b in pairs if a in conds and b in conds]
        if lines:
            L += ["Paired (by problem):", ""] + lines + [""]
        L += ["Per problem (correct runs):", "", "| id | " + " | ".join(conds) + " |",
              "|---|" + "---|" * len(conds)]
        per: dict[str, dict[str, list[bool]]] = defaultdict(lambda: defaultdict(list))
        for r in rs_s:
            per[r["id"]][r["condition"]].append(bool(r["answer_correct"]))
        for pid in sorted(per):
            L.append(f"| {pid} | " + " | ".join(
                f"{sum(per[pid][c])}/{len(per[pid][c])}" if per[pid][c] else "–" for c in conds) + " |")
        L.append("")
    return "\n".join(L)


# --- main ----------------------------------------------------------------------

def run_seed(base: Optional[int], run_idx: int) -> Optional[int]:
    """The sampling seed of run `run_idx`: base + run_idx, the same for every task
    and condition, so run r of condition A and run r of condition B start from the
    same randomness. None (unseeded) when base is None."""
    return None if base is None else base + run_idx


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Eval 010 — ReAct vs plan-and-execute vs both.")
    ap.add_argument("--config", default=None)
    ap.add_argument("--summarize", nargs="+", metavar="RUN_DIR",
                    help="print one summary over the runs.jsonl of these run dirs, then exit")
    ap.add_argument("--suites", default=",".join(SUITES))
    ap.add_argument("--strategies", default=None, help=f"comma list from {list(STRATEGIES)}")
    ap.add_argument("--problems", default=None, help="comma list of ids (either suite)")
    ap.add_argument("--n-runs", type=int, default=None)
    ap.add_argument("--stub", action="store_true")
    ap.add_argument("--no-logs", action="store_true")
    ap.add_argument("--calendar", choices=("on", "off"), default=None,
                    help="override assistant.calendar (the weekday->date note)")
    ap.add_argument("--calculator", choices=("on", "off"), default=None,
                    help="override assistant.calculator (a `calc` tool in the assistant world)")
    ap.add_argument("--harness", choices=("weak", "strong"), default=None,
                    help="override assistant.harness; weak = bare ReAct loop (no calendar, calc, "
                         "provenance check or nudge)")
    ap.add_argument("--dates", choices=("on", "off"), default=None,
                    help="override assistant.dates (a `date_calc` tool in the assistant world)")
    ap.add_argument("--guide", choices=("on", "off"), default=None,
                    help="override assistant.guide (recovery hints in errors, answer review)")
    ap.add_argument("--grounding", choices=("on", "off"), default=None,
                    help="override assistant.grounding (the provenance check on written values)")
    ap.add_argument("--empty-nudge", choices=("on", "off"), default=None,
                    help="override assistant.empty_nudge (one nudge after an empty reply)")
    ap.add_argument("--text-calls", choices=("on", "off"), default=None,
                    help="override assistant.text_calls (run tool calls the model wrote as text)")
    ap.add_argument("--ambiguity", choices=("on", "off"), default=None,
                    help="override assistant.ambiguity (refuse writes that pick one of several matches)")
    ap.add_argument("--search", choices=world.SEARCH_MODES, default=None,
                    help="override assistant.search (how search_notes / search_events match)")
    ap.add_argument("--sampling-seed", default=None, metavar="N|off",
                    help="override sampling_seed: run r of every task is sampled with seed N + r, so "
                         "conditions are paired on the model's randomness; off = unseeded")
    ap.add_argument("--model", default=None, help="override the model section's model_name (e.g. another Ollama model)")
    ap.add_argument("--runs-root", default=None, help="override paths.runs_root (where the run dir goes)")
    ap.add_argument("--split-by", default=None, metavar="FIELD[,FIELD]",
                    help="with --summarize: a record whose FIELD is true gets `+FIELD` on its condition")
    args = ap.parse_args(argv)
    if args.summarize:
        recs = [json.loads(line) for d in args.summarize
                for line in (Path(d) / "runs.jsonl").read_text().splitlines() if line.strip()]
        split = [f.strip() for f in (args.split_by or "").split(",") if f.strip()]
        for r in recs:
            r["condition"] += "".join(f"+{f}" for f in split if r.get(f))
        print(_summarize(recs))
        return 0
    if not args.config:
        ap.error("--config is required")

    cfg = runlib._load_config(Path(args.config))
    suites = [s.strip() for s in args.suites.split(",") if s.strip()]
    for s in suites:
        if s not in SUITES:
            raise SystemExit(f"unknown suite {s!r}; one of {SUITES}")
    strategies = [s.strip() for s in (args.strategies or ",".join(cfg.get("strategies") or STRATEGIES)).split(",")]
    for s in strategies:
        if s not in STRATEGIES:
            raise SystemExit(f"unknown strategy {s!r}; one of {STRATEGIES}")
    wanted = {p.strip() for p in args.problems.split(",")} if args.problems else None
    n_runs = args.n_runs if args.n_runs is not None else int(cfg.get("n_runs", 3))
    temperature = float(cfg.get("temperature", 0.2))
    sseed = cfg.get("sampling_seed") if args.sampling_seed is None else args.sampling_seed
    sampling_seed = None if sseed in (None, "off", "none") else int(sseed)

    astro_all = runlib._load_dataset(cfg) if "astro" in suites else []
    astro = [p for p in astro_all if p.get("oracle_cards") and (wanted is None or p["id"] in wanted)]
    constants = runlib._load_dataset_constants(cfg) if "astro" in suites else {}
    asst = []
    if "assistant" in suites:
        asst = json.loads(runlib._resolve_path(cfg["paths"]["assistant_dataset"]).read_text())
        asst = [t for t in asst if wanted is None or t["id"] in wanted]
    jobs = [("astro", p) for p in astro] + [("assistant", t) for t in asst]
    if not jobs:
        raise SystemExit("no problems matched")

    acfg = cfg.get("astro") or {}
    pool_list = card_pool(astro_all) if astro_all else []
    library = harness_bridge.CardLibrary(pool_list)
    pool = {c["name"]: c for c in pool_list}
    pcfg = harness_bridge.program_config(cfg.get("program") or {}, temperature=temperature)
    rc = cfg.get("react") or {}
    rcfg = ReactConfig(max_rounds=int(rc.get("max_rounds", 16)), max_tokens=int(rc.get("max_tokens", 2048)),
                       temperature=temperature)
    ac = cfg.get("assistant") or {}
    calendar = bool(ac.get("calendar", False)) if args.calendar is None else args.calendar == "on"
    calculator = bool(ac.get("calculator", False)) if args.calculator is None else args.calculator == "on"
    weak = (args.harness or ac.get("harness") or "strong") == "weak"
    search = args.search or ac.get("search") or "literal"
    dates = bool(ac.get("dates", False)) if args.dates is None else args.dates == "on"
    guide = bool(ac.get("guide", False)) if args.guide is None else args.guide == "on"
    grounding = bool(ac.get("grounding", True)) if args.grounding is None else args.grounding == "on"
    empty_nudge = bool(ac.get("empty_nudge", True)) if args.empty_nudge is None else args.empty_nudge == "on"
    text_calls = bool(ac.get("text_calls", False)) if args.text_calls is None else args.text_calls == "on"
    ambiguity = bool(ac.get("ambiguity", False)) if args.ambiguity is None else args.ambiguity == "on"
    if weak:
        calendar = calculator = dates = guide = grounding = empty_nudge = text_calls = ambiguity = False
        if any(s != "react" for s in strategies if "assistant" in suites):
            raise SystemExit("--harness weak runs the react strategy only")
    mcfg = cfg.get("model") or cfg["local_model"]
    if args.model:
        mcfg = {**mcfg, "model_name": args.model}
    asst_name = Path(cfg["paths"]["assistant_dataset"]).name if "assistant" in suites else None
    tcfg = ToolPlanConfig(**(ac.get("toolplan") or {}), temperature=temperature)
    model = None if args.stub else harness_bridge.model_from_cfg(mcfg)
    if model is not None:
        w = model.warmup()
        print(f"warmup: {w}")

    if args.runs_root:
        cfg.setdefault("paths", {})["runs_root"] = args.runs_root
    run_dir = runlib._make_run_dir(cfg, runlib._make_run_id())
    out_path = run_dir / "runs.jsonl"
    logs_dir = None if args.no_logs else run_dir / "logs"
    if logs_dir:
        logs_dir.mkdir(parents=True, exist_ok=True)
    total = sum(n_runs for suite, _ in jobs for s in strategies if s in SUITE_STRATEGIES[suite])
    print(f"eval 010 — strategies {strategies} · {len(astro)} astro + {len(asst)} assistant × N={n_runs} "
          f"= {total} runs · {'stub' if args.stub else mcfg['model_name']} "
          f"· calendar={calendar} calculator={calculator} harness={'weak' if weak else 'strong'} search={search} dates={dates} guide={guide} "
          f"grounding={grounding} empty_nudge={empty_nudge} text_calls={text_calls} ambiguity={ambiguity} "
          f"sampling_seed={sampling_seed}")
    print(f"run dir: {run_dir}\n" + "-" * 78)

    records: list[dict[str, Any]] = []
    t0 = time.monotonic()
    cell = 0
    with out_path.open("a") as fh:
        for suite, item in jobs:
            for strategy in strategies:
                if strategy not in SUITE_STRATEGIES[suite]:
                    continue
                cond = f"{suite}_{strategy}"
                for run_idx in range(n_runs):
                    cell += 1
                    seed = run_seed(sampling_seed, run_idx)
                    if model is not None:
                        model.seed = seed
                    if suite == "astro":
                        m = astro_stub(item) if args.stub else model
                        tol = item.get("tolerance_rel", cfg.get("default_tolerance_rel", 0.01))
                        rec, log = run_astro(m, item, strategy, acfg=acfg, library=library, pool=pool,
                                             constants=constants, pcfg=pcfg, rcfg=rcfg,
                                             temperature=temperature, tol=tol)
                    else:
                        m = assistant_stub(item) if args.stub else model
                        rec, log = run_assistant(m, item, strategy, tcfg=tcfg,
                                                 max_rounds=int(ac.get("max_rounds", 10)),
                                                 react_max_tokens=int(ac.get("react_max_tokens", 2048)),
                                                 calendar=calendar, calculator=calculator, weak=weak,
                                                 search=search, dates=dates, guide=guide,
                                                 grounding=grounding, empty_nudge=empty_nudge,
                                                 text_calls=text_calls, ambiguity=ambiguity)
                    rec = {"id": item["id"], "suite": suite, "strategy": strategy, "condition": cond,
                           "run_idx": run_idx, "sampling_seed": seed,
                           "model": "stub" if args.stub else mcfg["model_name"],
                           **({"dataset": asst_name} if suite == "assistant" else {}), **rec}
                    fh.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
                    fh.flush()
                    records.append(rec)
                    if logs_dir is not None:
                        (logs_dir / f"{item['id']}__{cond}__run{run_idx}.log").write_text(
                            f"{item['id']} {cond} run{run_idx} correct={rec['answer_correct']}\n\n{log}\n")
                    print(f"[{cell:>4}/{total}] {item['id']:<10} {cond:<22} r{run_idx} "
                          f"{'✓' if rec['answer_correct'] else '✗'}  stages={'+'.join(rec['stages'])}  "
                          f"tok={rec['completion_tokens']:>5}  {rec['model_latency_s']:>6.1f}s", flush=True)

    summary = _summarize(records)
    (run_dir / "summary.md").write_text(summary)
    runlib._update_latest_symlink(runlib._runs_root(cfg), run_dir)
    print("-" * 78 + f"\nwrote {len(records)} runs in {time.monotonic() - t0:.1f}s -> {out_path}\n\n{summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
