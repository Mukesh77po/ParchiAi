.PHONY: run eval-all report reproduce reproduce-live

PYTHON ?= python
LLM ?= live
JUDGE ?= live

run:
	$(PYTHON) app/launch.py

eval-all:
	$(PYTHON) scripts/run_eval.py --profile baseline_mid --llm $(LLM) --judge $(JUDGE)
	$(PYTHON) scripts/run_eval.py --profile baseline_frontier --llm $(LLM) --judge $(JUDGE)
	$(PYTHON) scripts/run_eval.py --profile optimized --llm $(LLM) --judge $(JUDGE)
	$(PYTHON) scripts/run_eval.py --profile optimized --disable no_cache --llm $(LLM) --judge $(JUDGE)
	$(PYTHON) scripts/run_eval.py --profile optimized --disable no_rerank --llm $(LLM) --judge $(JUDGE)
	$(PYTHON) scripts/run_eval.py --profile optimized --disable no_router --llm $(LLM) --judge $(JUDGE)
	$(PYTHON) scripts/run_eval.py --profile optimized --disable no_compression --llm $(LLM) --judge $(JUDGE)
	$(PYTHON) scripts/run_eval.py --profile optimized --disable full_history --llm $(LLM) --judge $(JUDGE)
	$(PYTHON) scripts/ablate.py
	$(PYTHON) scripts/cache_curve.py --llm $(LLM)

report:
	$(PYTHON) scripts/ablate.py
	$(PYTHON) scripts/make_report.py

reproduce:
	$(MAKE) eval-all LLM=replay JUDGE=replay
	$(PYTHON) scripts/reproduce.py
	$(MAKE) report

reproduce-live:
	$(MAKE) eval-all LLM=live JUDGE=live
	$(MAKE) report
