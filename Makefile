PYTHON ?= python
PYTEST ?= pytest

.PHONY: test smoke no-leakage data embed eval bench

test:
	$(PYTEST) -v

smoke:
	$(PYTEST) -v tests/test_smoke.py

no-leakage:
	$(PYTEST) -v tests/test_no_leakage.py

data:
	$(PYTHON) -m src.data.load_scifact

embed:
	$(PYTHON) -m src.embed.embedder

eval:
	$(PYTHON) -m src.bench.retrieval_eval

bench:
	$(PYTHON) -m src.bench.embed_bench
