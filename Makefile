export PYTHONPATH := src

.PHONY: test smoke run lint
test:
	python -m pytest -q
smoke:
	python -m housingx.run --folds 3 --out /tmp/housing-smoke
run:
	python -m housingx.run
lint:
	ruff check .
