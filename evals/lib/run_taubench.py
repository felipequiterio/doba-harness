"""Eval 011 — tau-bench (retail / airline) with the DOBA harness as the agent.

tau-bench (Sierra, 2024) is a customer-service benchmark: a simulated user
(an LLM given a hidden goal) talks to the agent over several turns; the agent
has the domain's tools and a written policy; a task passes when the database
ends in the expected state and the required facts were said.

This runner drives tau-bench's own environments, tools, tasks and reward
with:
- the agent: `harness.run_agent` between user turns (the model's text reply
  is the `respond` action, sent to the user), on a local Ollama model or an
  OpenAI-compatible one;
- the user: tau-bench's LLM user prompt (`LLMUserSimulationEnv`), called
  through `harness.OpenAIModel` (key from the config's key file, never
  logged), at temperature 0 so every condition meets the same user. A
  '###STOP###' that is not the whole message (the prompt says it must be)
  is dropped when the message is a go-ahead ("Yes, I confirm.\n###STOP###",
  up to 3 times a conversation), so the agent can act on it.

Conditions:
- weak: the bare loop (no provenance check, no empty-reply nudge, no text
  tool calls, no gates);
- strong: provenance check on every *_id / *_ids argument (an id must come
  from the user or a tool result), empty-reply nudge, tool calls written as
  text, and the confirmation gate (harness.confirm: a write runs only after
  the user's latest message is a yes) from the policy's "obtain explicit
  user confirmation (yes) to proceed".

tau-bench must be importable (run with its venv's python and PYTHONPATH
pointing at this repo and evals/).

    <tau-venv>/bin/python -m lib.run_taubench --env retail --split dev --model qwen3.5:4b \\
        --harness strong --out 011-taubench/results/dev-4b-strong
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any, Optional

from harness import ConfirmGate, OllamaModel, OpenAIModel, Tool, ToolRegistry, Trace, run_agent
from harness.confirm import is_yes, write_prefixes

from tau_bench.envs import get_env
from tau_bench.envs.user import LLMUserSimulationEnv
from tau_bench.types import Action, RESPOND_ACTION_NAME

KEY_FILE = "~/.config/doba/openrouter_key"
OPENROUTER = "https://openrouter.ai/api/v1"
STOP = "###STOP###"
WRITES = ("cancel_", "modify_", "return_", "exchange_", "book_", "update_", "send_")
SYSTEM = ("You are a customer service agent. Follow the policy below. Use the tools to look things up and "
          "to act; reply to the user in plain text. One tool call at a time.\n\n")


class HarnessUser(LLMUserSimulationEnv):
    """tau-bench's LLM user, through harness.OpenAIModel."""

    def __init__(self, model: Any) -> None:            # no super().__init__: it would call the API
        self.model = model
        self.messages: list[dict[str, Any]] = []
        self.total_cost = 0.0
        self.prompt_tokens = self.completion_tokens = 0
        self.stops_deferred = 0

    def generate_next_message(self, messages: list[dict[str, Any]]) -> str:
        r = self.model.chat(messages, temperature=0.0, max_tokens=1024)
        self.prompt_tokens += r.prompt_tokens
        self.completion_tokens += r.completion_tokens
        content = r.content
        if (STOP in content and content.strip() != STOP and is_yes(content.replace(STOP, ""))
                and self.stops_deferred < 3):
            # The prompt says '###STOP###' is a standalone message. Gemini as the user
            # writes "Yes.\n###STOP###", which ends the conversation before the agent
            # can act on the yes (3 of 12 smoke conversations, all after the agent
            # rightly asked for confirmation). A go-ahead is sent without the marker
            # (up to 3 times a conversation); "Thanks!\n###STOP###" ends it.
            content = content.replace(STOP, "").strip()
            self.stops_deferred += 1
        self.messages.append({"role": "assistant", "content": content})
        return content

    def get_total_cost(self) -> float:
        return 0.0


def openrouter(name: str) -> OpenAIModel:
    return OpenAIModel(name, base_url=OPENROUTER, api_key_file=KEY_FILE,
                       extra_body={"reasoning": {"enabled": False}}, default_max_tokens=2048)


def agent_model(name: str, num_ctx: int, seed: Optional[int]) -> Any:
    if "/" in name:                                     # an OpenRouter id, e.g. google/gemini-2.5-flash
        m = openrouter(name)
    else:
        m = OllamaModel(name, options={"num_ctx": num_ctx, "num_gpu": 99}, keep_alive="30m",
                        default_max_tokens=2048)
    m.seed = seed
    return m


def solve(env: Any, idx: int, model: Any, strong: bool, *, max_steps: int = 30,
          rounds_per_turn: int = 10) -> dict[str, Any]:
    """One task: reset, then agent turns and user turns until done or max_steps actions."""
    reset = env.reset(task_index=idx)
    st = {"done": False, "reward": 0.0, "steps": 0, "info": None}
    tr = Trace()

    def act(name: str, kwargs: dict[str, Any]) -> str:
        if st["done"]:
            raise RuntimeError("the conversation is over")
        r = env.step(Action(name=name, kwargs=kwargs))
        st["steps"] += 1
        if r.done:
            st["done"], st["reward"], st["info"] = True, r.reward, r.info.model_dump()
        return r.observation

    reg = ToolRegistry()
    for info in env.tools_info:
        f = info["function"]
        props = (f.get("parameters") or {}).get("properties") or {}
        grounded = tuple(k for k in props if k.endswith("_id") or k.endswith("_ids")) if strong else ()
        reg.register(Tool(f["name"], f.get("description", ""), f["parameters"],
                          (lambda _n: (lambda **kw: act(_n, kw)))(f["name"]), grounded=grounded))
    gate = ConfirmGate(write_prefixes(WRITES)) if strong else None
    msgs: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM + env.wiki},
                                  {"role": "user", "content": reset.observation}]
    turns = 0
    while not st["done"] and st["steps"] < max_steps:
        ag = run_agent(model, reg, msgs, max_rounds=rounds_per_turn, max_tokens=2048, think=False,
                       temperature=0.0, stop_tools=("transfer_to_human_agents",),
                       empty_nudges=1 if strong else 0, grounding=strong, text_calls=strong,
                       gates=[gate] if gate else (), trace=tr)
        msgs = ag.messages
        turns += 1
        if st["done"] or st["steps"] >= max_steps or ag.stopped_reason == "model_error":
            break
        user = act(RESPOND_ACTION_NAME, {"content": ag.content or "..."})
        if st["done"]:
            break
        msgs.append({"role": "user", "content": user})
        if gate:
            gate.user_said(user)
    calls = tr.calls
    ev = [e["kind"] for e in tr.events]
    return {
        "task_id": idx, "reward": st["reward"], "done": st["done"], "steps": st["steps"], "turns": turns,
        "n_model_calls": len(calls),
        "prompt_tokens": sum(c.prompt_tokens for c in calls),
        "completion_tokens": sum(c.completion_tokens for c in calls),
        "model_latency_s": round(sum(c.latency_s for c in calls), 2),
        "peak_context_tokens": max((c.prompt_tokens for c in calls), default=0),
        "gate_blocks": ev.count("gate_block"), "empty_nudges": ev.count("empty_reply_nudge"),
        "text_call_rounds": ev.count("text_tool_calls"), "model_errors": ev.count("model_error"),
        "tool_errors": sum(1 for e in tr.events if e["kind"] == "tool" and not e.get("ok")),
        "actions": [a.model_dump() for a in env.actions],
        "reward_info": (st["info"] or {}).get("reward_info"),
        "user_stops_deferred": env.user.stops_deferred,
        "user_prompt_tokens": env.user.prompt_tokens, "user_completion_tokens": env.user.completion_tokens,
        "messages": {"agent": msgs, "user": env.user.messages},
    }


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Eval 011 — tau-bench with the DOBA harness.")
    ap.add_argument("--env", default="retail", choices=("retail", "airline"))
    ap.add_argument("--split", default="test", choices=("test", "dev", "train"))
    ap.add_argument("--tasks", default=None, help="comma list or a:b range of task indices")
    ap.add_argument("--model", required=True, help="Ollama name, or an OpenRouter id (provider/name)")
    ap.add_argument("--user-model", default="google/gemini-2.5-flash")
    ap.add_argument("--harness", choices=("weak", "strong"), required=True)
    ap.add_argument("--num-ctx", type=int, default=32768)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--max-steps", type=int, default=30)
    ap.add_argument("--out", required=True, help="output dir (results.jsonl + one messages file per task)")
    a = ap.parse_args(argv)

    env = get_env(a.env, user_strategy="human", user_model="none", task_split=a.split, task_index=0)
    env.user = HarnessUser(openrouter(a.user_model))
    n = len(env.tasks)
    if a.tasks and ":" in a.tasks:
        lo, hi = a.tasks.split(":")
        idxs = list(range(int(lo or 0), min(int(hi or n), n)))
    elif a.tasks:
        idxs = [int(x) for x in a.tasks.split(",")]
    else:
        idxs = list(range(n))
    model = agent_model(a.model, a.num_ctx, a.seed)
    if hasattr(model, "warmup"):
        model.warmup()
    out = Path(a.out)
    (out / "messages").mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["task_id"] for l in (out / "results.jsonl").read_text().splitlines()
            if l.strip()} if (out / "results.jsonl").exists() else set()
    (out / "config.json").write_text(json.dumps(vars(a), indent=1))
    t0 = time.monotonic()
    with (out / "results.jsonl").open("a") as fh:
        for k, i in enumerate(idxs):
            if i in done:
                continue
            env.user = HarnessUser(env.user.model)
            try:
                rec = solve(env, i, model, a.harness == "strong", max_steps=a.max_steps)
            except Exception as e:                       # keep going; the task scores 0
                rec = {"task_id": i, "reward": 0.0, "crash": repr(e)}
            msgs = rec.pop("messages", None)
            if msgs is not None:
                (out / "messages" / f"{i:03d}.json").write_text(json.dumps(msgs, ensure_ascii=False, indent=1,
                                                                          default=str))
            rec.update({"env": a.env, "split": a.split, "model": a.model, "harness": a.harness})
            fh.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
            fh.flush()
            print(f"[{k + 1:>3}/{len(idxs)}] task {i:>3} reward={rec['reward']:.0f} steps={rec.get('steps')} "
                  f"calls={rec.get('n_model_calls')} gate={rec.get('gate_blocks')} "
                  f"{rec.get('model_latency_s', 0):.0f}s {'CRASH ' + rec['crash'] if 'crash' in rec else ''}",
                  flush=True)
    print(f"done in {time.monotonic() - t0:.0f}s -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
