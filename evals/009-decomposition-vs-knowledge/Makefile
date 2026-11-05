# 009 — Decomposition × knowledge: does plan-then-execute substitute for the
# formula cards, and does BM25 retrieval stand in for the oracle?
#
#   make smoke — stub, no Ollama, <1s
#   make quick — 3 hard problems × 6 conditions × N=2 = 36 cells (~1-1.5 h)
#   make run   — 008's 5 problems × 6 conditions × N=3 = 90 cells (~3-3.5 h)
#
# mono_oracle is 008's mono and is not re-run by default; add it with
#   make run CONDITIONS=mono_none,...,mono_oracle

ROOT      := ..
PY        := cd $(ROOT) && uv run python
CONFIG    := $(abspath config.yaml)

QUICK_PROBLEMS := astro-028,astro-031,astro-014
RUN_PROBLEMS   := astro-005,astro-014,astro-028,astro-031,astro-035
CONDITIONS     ?= mono_none,decomp_none,mono_rag,decomp_rag,decomp_oracle,decomp_oracle_nogiven
ALL_CONDITIONS := mono_none,decomp_none,mono_rag,decomp_rag,mono_oracle,decomp_oracle,decomp_oracle_nogiven

.PHONY: help smoke quick run list-runs clean-latest

help:
	@awk 'BEGIN {FS = ":.*?##"} /^[a-zA-Z_-]+:.*?##/ {printf "  \033[36m%-13s\033[0m %s\n", $$1, $$2}' $(MAKEFILE_LIST)

smoke: ## Stub end-to-end (no model) — every condition wired.
	$(PY) -m lib.run_knowledge --config $(CONFIG) --stub \
	  --problems $(QUICK_PROBLEMS) --n-runs 1 --no-logs --conditions $(ALL_CONDITIONS)

quick: ## 3 hard problems × 6 conditions × N=2.
	$(PY) -m lib.run_knowledge --config $(CONFIG) \
	  --problems $(QUICK_PROBLEMS) --n-runs 2 --conditions $(CONDITIONS)

run: ## 5 problems × 6 conditions × N=3.
	$(PY) -m lib.run_knowledge --config $(CONFIG) \
	  --problems $(RUN_PROBLEMS) --n-runs 3 --conditions $(CONDITIONS)

list-runs: ## List historical runs under results/.
	@find results -maxdepth 1 -mindepth 1 -type d -not -name '.*' -printf '%f\n' 2>/dev/null | sort

clean-latest: ## Wipe only the latest run dir.
	@target=$$(readlink results/latest 2>/dev/null); \
	if [ -n "$$target" ]; then rm -rf results/$$target results/latest; echo "wiped results/$$target"; \
	else echo "no latest run to wipe"; fi
