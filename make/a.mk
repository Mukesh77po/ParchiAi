.PHONY: setup test security-check prompt6-grid prompt6-report build-index integrate-1 integrate-2 integrate-3 measure record scale-model reconcile-deck definition-of-done check-pricing llm-smoke

setup:
	python -m pip install -r requirements.txt

test:
	python -m pytest -q

security-check:
	python scripts/security_check.py

prompt6-grid:
	python scripts/prompt6_grid.py $(P6_ARGS)

prompt6-report:
	python scripts/prompt6_report.py

build-index:
	python scripts/build_index.py

integrate-1 integrate-2 integrate-3:
	python scripts/integrate.py $(@:integrate-%=%) --llm $(LLM) --judge $(JUDGE)

measure:
	python scripts/measure_infra.py $(MEASURE_ARGS)

record:
	python scripts/gate_check.py --llm live
	$(MAKE) eval-all

scale-model:
	python scripts/scale_model.py

reconcile-deck:
	python scripts/reconcile_deck.py

definition-of-done:
	python scripts/definition_of_done.py

check-pricing:
	python scripts/check_pricing.py

llm-smoke:
	python scripts/llm_smoke.py $(SMOKE_ARGS)
