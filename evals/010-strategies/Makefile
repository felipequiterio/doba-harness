# 010 — ReAct vs plan-and-execute vs plan with a fallback (harness core).
#
#   make smoke     — stub, no Ollama, every suite × strategy wired (<2 s)
#   make assistant — 30 assistant requests × 4 strategies × N=3 = 360 runs
#   make astro     — 38 astro problems × 4 strategies × N=3 = 456 runs
#   make respond   — assistant: plan_respond + adaptive (180 runs)
#   make heldout   — react, adaptive, plan on the held-out assistant set (v2)
#   make v3        — third set: react 2x2 (calendar x calc) + plan, adaptive (540 runs)
#   make big       — v3 with Gemini 2.5 Flash (OpenRouter): weak and strong harness; 4B weak
#   make v4        — fourth set: date tool. 4B weak / strong / strong+dates, Gemini weak / strong / strong+dates
#   make v5        — fifth set: guidance. 4B and Gemini: weak / strong+dates / strong+dates+guide
#   make run       — both

ROOT       := ..
PY         := cd $(ROOT) && uv run python
CONFIG     := $(abspath config.yaml)

.PHONY: help smoke assistant respond heldout v3 big v4 v5 v6 v7 astro run list-runs

help:
	@awk 'BEGIN {FS = ":.*?##"} /^[a-zA-Z_-]+:.*?##/ {printf "  \033[36m%-11s\033[0m %s\n", $$1, $$2}' $(MAKEFILE_LIST)

smoke: ## Stub end-to-end (no model): every suite × strategy, N=1.
	$(PY) -m lib.run_strategies --config $(CONFIG) --stub --n-runs 1 --no-logs

assistant: ## Assistant suite: 30 requests × 4 strategies × N=3.
	$(PY) -m lib.run_strategies --config $(CONFIG) --suites assistant

respond: ## Assistant: plan_respond + adaptive × N=3.
	$(PY) -m lib.run_strategies --config $(CONFIG) --suites assistant --strategies plan_respond,adaptive

heldout: ## Held-out assistant set (v2): react, adaptive, plan × N=3.
	$(PY) -m lib.run_strategies --config $(abspath config_heldout.yaml) --suites assistant --strategies plan,react,adaptive

V3 := $(PY) -m lib.run_strategies --config $(abspath config_v3.yaml) --suites assistant

v3: ## Third set (v3): react with calendar x calc on/off, plan and adaptive with both.
	$(V3) --strategies react,plan,adaptive --calendar on --calculator on
	$(V3) --strategies react --calendar on --calculator off
	$(V3) --strategies react --calendar off --calculator on
	$(V3) --strategies react --calendar off --calculator off

BIG := $(PY) -m lib.run_strategies --config $(abspath config_v3_big.yaml) --suites assistant --strategies react

big: ## v3 reference: Gemini 2.5 Flash weak + strong harness, and the 4B with the weak harness.
	$(BIG) --harness weak
	$(BIG) --harness strong --calendar on
	$(V3) --strategies react --harness weak

V4  := $(PY) -m lib.run_strategies --config $(abspath config_v4.yaml) --suites assistant --strategies react
V4B := $(PY) -m lib.run_strategies --config $(abspath config_v4_big.yaml) --suites assistant --strategies react

v4: ## Fourth set (v4): the date tool, 4B and Gemini (270 local + 270 API runs).
	$(V4) --harness weak
	$(V4) --harness strong --dates off
	$(V4) --harness strong --dates on
	$(V4B) --harness weak
	$(V4B) --harness strong --dates off
	$(V4B) --harness strong --dates on

V5  := $(PY) -m lib.run_strategies --config $(abspath config_v5.yaml) --suites assistant --strategies react
V5B := $(PY) -m lib.run_strategies --config $(abspath config_v5_big.yaml) --suites assistant --strategies react
V6  := $(PY) -m lib.run_strategies --config $(abspath config_v6.yaml) --suites assistant --strategies react
V6B := $(PY) -m lib.run_strategies --config $(abspath config_v6_big.yaml) --suites assistant --strategies react
V7  := $(PY) -m lib.run_strategies --config $(abspath config_v7.yaml) --suites assistant --strategies react
V7B := $(PY) -m lib.run_strategies --config $(abspath config_v7_big.yaml) --suites assistant --strategies react

v5: ## Fifth set (v5): guidance (recovery hints, answer review), 4B and Gemini (270 local + 270 API runs).
	$(V5) --harness weak
	$(V5) --harness strong --guide off
	$(V5) --harness strong --guide on
	$(V5B) --harness weak
	$(V5B) --harness strong --guide off
	$(V5B) --harness strong --guide on
v6: ## Sixth set (v6): the ambiguity gate, 4B and Gemini, seeded (270 local + 270 API runs).
	$(V6) --harness weak
	$(V6) --harness strong
	$(V6) --harness strong --ambiguity on
	$(V6B) --harness weak
	$(V6B) --harness strong
	$(V6B) --harness strong --ambiguity on
v7: ## Seventh set (v7): ambiguity gate v2, 4B and Gemini, seeded (270 local + 270 API runs).
	$(V7) --harness weak
	$(V7) --harness strong
	$(V7) --harness strong --ambiguity on
	$(V7B) --harness weak
	$(V7B) --harness strong
	$(V7B) --harness strong --ambiguity on

astro: ## Astro suite: 38 problems × 4 strategies × N=3.
	$(PY) -m lib.run_strategies --config $(CONFIG) --suites astro

run: ## Both suites.
	$(PY) -m lib.run_strategies --config $(CONFIG)

list-runs: ## List historical runs under results/.
	@find results -maxdepth 1 -mindepth 1 -type d -not -name '.*' -printf '%f\n' 2>/dev/null | sort
