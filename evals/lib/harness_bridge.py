"""Evals → harness core. Turns an eval problem + config into a
`harness.solve_program` call and its result into an eval record.

The harness knows nothing about eval datasets, cards or config files; this
module is the only place the two meet."""

from __future__ import annotations

import json
from typing import Any, Optional

from harness import (CardLibrary, OllamaModel, OpenAIModel, ProgramConfig, ProgramResult, ScriptedModel, Selection,
                     Trace, select_cards, solve_program)
from harness.knowledge import equation_key

SI_NOTE = ("Input names carry their units (`_m` metres, `_rad` radians, `_deg` degrees: trig "
           "functions take radians, so convert degrees with radians()). Write any number you "
           "add in SI units, and compute the answer in SI units.")


def model_from_cfg(local: dict[str, Any]) -> Any:
    """A model from an eval config's model section: `OllamaModel` by default,
    `OpenAIModel` for provider openai / openrouter (key from `api_key_env`)."""
    extra = local.get("extra_body") or {}
    if (local.get("provider") or "ollama").lower() in ("openai", "openrouter"):
        return OpenAIModel(local["model_name"], base_url=local["base_url"],
                           api_key_env=local.get("api_key_env"), api_key_file=local.get("api_key_file"),
                           extra_body=extra,
                           default_max_tokens=int(local.get("max_tokens") or 2048))
    return OllamaModel(local["model_name"], base_url=local.get("base_url") or "http://localhost:11434",
                       options=extra.get("options") or {}, keep_alive=extra.get("keep_alive", "30m"),
                       default_max_tokens=int(local.get("max_tokens") or 4096))


def program_config(hcfg: dict[str, Any], *, think: Optional[bool] = None,
                   temperature: Optional[float] = None,
                   extract: Optional[bool] = None) -> ProgramConfig:
    """`ProgramConfig` from a config's `harness:` section; `think` overrides
    plan thinking, `temperature` the sampling temperature (the eval's own),
    `extract` turns input extraction on or off."""
    keys = ProgramConfig.__dataclass_fields__
    unknown = sorted(set(hcfg) - set(keys))
    if unknown:
        raise ValueError(f"unknown keys in harness config: {unknown}")
    cfg = ProgramConfig(**hcfg)
    if temperature is not None:
        cfg.temperature = temperature
    if think is not None:
        cfg.plan_think = think
    if extract is not None:
        cfg.extract_inputs = extract
    return cfg


def stub_model(problem: dict[str, Any]) -> ScriptedModel:
    """Wiring smoke: picks the oracle cards that are in the library, extracts
    nothing, then writes a one-step program returning the expected value."""
    v = problem["expected"]["value"]
    program = json.dumps({"steps": [{"name": "answer", "expr": f"{v:.10g}"}], "answer": "answer"})
    oracle = [c["name"] for c in problem.get("oracle_cards") or []]

    def reply(messages, kw):
        props = (kw.get("format") or {}).get("properties") or {}
        if "inputs" in props:
            return '{"inputs": []}'
        if "cards" in props:
            names = props["cards"]["items"].get("enum") or []
            return json.dumps({"cards": [n for n in oracle if n in names]})
        return program
    return ScriptedModel([reply], name="stub")


def select(model: Any, problem: dict[str, Any], library: CardLibrary, *, k: int,
           rcfg: dict[str, Any], temperature: float, trace: Trace,
           expand: bool = False) -> Selection:
    """The model picks up to k cards from `library` for this problem
    (config: the `retrieval:` section's select_* keys); `expand` fills the
    free slots with the picked cards' dependencies."""
    return select_cards(model, problem["statement"], library, k=k,
                        shortlist=int(rcfg.get("select_shortlist", 40)),
                        think=bool(rcfg.get("select_think", False)),
                        max_tokens=int(rcfg.get("select_max_tokens", 1024)),
                        temperature=temperature, expand=expand, trace=trace)


def card_recall(cards: list[dict[str, Any]], oracle: list[dict[str, Any]],
                pool: dict[str, dict[str, Any]]) -> float:
    """Like `retrieve.recall`, but a card with the same equation as an oracle
    card counts (the library keeps one of `vis-viva` / `orbital-speed-from-energy`).
    `pool` maps names to the corpus cards (oracle cards are looked up there,
    since the same name can carry a differently written equation per problem)."""
    if not oracle:
        return 1.0
    got = {equation_key(c) for c in cards}
    return sum(equation_key(pool.get(c["name"], c)) in got for c in oracle) / len(oracle)


def solve(model: Any, problem: dict[str, Any], *, reference: str, constants: dict[str, Any],
          use_given: bool, config: ProgramConfig, trace: Optional[Trace] = None) -> ProgramResult:
    inputs = ({k: float(v) for k, v in (problem.get("given") or {}).items()
               if isinstance(v, (int, float)) and not isinstance(v, bool)} if use_given else {})
    consts = {k: float(v) for k, v in constants.items()
              if isinstance(v, (int, float)) and not isinstance(v, bool)}
    return solve_program(model, problem["statement"], inputs=inputs, constants=consts,
                         reference=reference, notes=[SI_NOTE], config=config, trace=trace)


def record_fields(res: ProgramResult, expected_unit: str) -> tuple[str, dict[str, Any]]:
    """(final_text for scoring, fields for the runs.jsonl record)."""
    final_text = (f"FINAL_ANSWER: {res.value:.10g} {expected_unit}" if res.ok
                  else f"(harness: {res.status})")
    prog = res.program
    fields = {
        "completion_tokens": res.trace.completion_tokens,
        "prompt_tokens": res.trace.prompt_tokens,
        "n_tool_calls": len(res.values),
        "stopped_reason": res.status,
        "plan_ok": prog is not None,
        "n_steps": len(res.values),
        "n_planned": len(prog.steps) if prog else 0,
        "plan": [{"name": s.name, "expr": s.expr} for s in prog.steps] if prog else [],
        "answer_step": prog.answer if prog else None,
        "leaf_values": [{"id": i, "name": s.name, "expr": s.expr, "value": res.values.get(s.name),
                         "error": None} for i, s in enumerate(prog.steps, 1)] if prog else [],
        "final_value": res.value,
        "n_model_calls": len(res.trace.calls),
        "n_repairs": res.n_repairs,
        "repair_issues": [[i.render(a.program) for i in a.issues] for a in res.attempts if a.issues],
        "peak_context_tokens": res.trace.peak_context_tokens,
        "model_latency_s": round(res.trace.model_latency_s, 2),
        "extracted": ([{"name": q.si_name, "si_value": q.si_value, "written": q.note()}
                       for q in res.extraction.quantities] if res.extraction else None),
        "extract_dropped": res.extraction.dropped if res.extraction else None,
        "n_extract_repairs": res.extraction.n_repairs if res.extraction else None,
        "harness_error": res.error,
    }
    return final_text, fields
