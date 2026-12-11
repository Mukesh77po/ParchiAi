.PHONY: setup test build-index integrate-1 integrate-2 integrate-3 measure record

setup:
	python -m pip install -r requirements.txt

test:
	python -m pytest -q

build-index:
	python scripts/build_index.py

integrate-1 integrate-2 integrate-3:
	python scripts/integrate.py $(@:integrate-%=%)

measure:
	@echo "not built yet"

record:
	@echo "not built yet"
