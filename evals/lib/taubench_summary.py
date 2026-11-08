"""Eval 011 summary: pass rate per condition, paired differences, failure counts.

Conditions are the result dirs, `<env>-<model>-<harness>`; `strong-v1` is
the first strong run (confirm gate v1: one yes, one write).

    python3 -m lib.taubench_summary 011-taubench/results
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from lib import stats

GEMINI_IN, GEMINI_OUT = 0.30e-6, 2.50e-6      # US$ per token, Gemini 2.5 Flash on OpenRouter


def load(root: Path) -> dict[str, list[dict]]:
    out = {}
    for d in sorted(root.iterdir()):
        f = d / "results.jsonl"
        if not f.exists():
            continue
        rs = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
        for r in rs:
            r["id"] = r["task_id"]
            r["answer_correct"] = r.get("reward", 0) >= 1
            r["condition"] = d.name
        out[d.name] = rs
    return out


def main(argv: list[str]) -> int:
    runs = load(Path(argv[0] if argv else "011-taubench/results"))
    pct = lambda x: f"{100 * x:.0f}"
    print("| condition | pass^1 [95% CI] | tasks | median steps | median model s | gate blocks | crashes | US$ |")
    print("|---|---|---|---|---|---|---|---|")
    for c, rs in runs.items():
        ci = stats.rate_ci(rs)
        steps = sorted(r.get("steps", 0) for r in rs)
        lat = sorted(r.get("model_latency_s", 0) for r in rs)
        agent_usd = (sum(r.get("prompt_tokens", 0) for r in rs) * GEMINI_IN
                     + sum(r.get("completion_tokens", 0) for r in rs) * GEMINI_OUT) if "gemini" in c else 0.0
        user_usd = (sum(r.get("user_prompt_tokens", 0) for r in rs) * GEMINI_IN
                    + sum(r.get("user_completion_tokens", 0) for r in rs) * GEMINI_OUT)
        print(f"| {c} | {pct(ci.rate)}% [{pct(ci.lo)}–{pct(ci.hi)}] | {len(rs)} | {steps[len(steps) // 2]} | "
              f"{lat[len(lat) // 2]:.0f} | {sum(r.get('gate_blocks', 0) for r in rs)} | "
              f"{sum('crash' in r for r in rs)} | {agent_usd + user_usd:.2f} |")
    allr = [r for rs in runs.values() for r in rs]
    print()
    for env in ("retail", "airline"):
        conds = {c.split("-", 1)[1]: c for c in runs if c.startswith(env + "-")}
        for a, b in (("4b-strong", "4b-weak"), ("gemini-strong", "gemini-weak"), ("4b-weak", "gemini-weak"),
                     ("4b-strong", "gemini-weak"), ("4b-strong", "gemini-strong"),
                     ("4b-strong", "4b-strong-v1"), ("gemini-strong", "gemini-strong-v1")):
            if a in conds and b in conds:
                p = stats.paired(allr, conds[a], conds[b])
                print(f"{env}: {a} − {b}: {100 * p.delta:+.0f} pp [{100 * p.lo:+.0f}, {100 * p.hi:+.0f}] "
                      f"better/worse/tie {p.wins}/{p.losses}/{p.ties} p={p.p_sign:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
