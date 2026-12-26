.PHONY: test eval run

test:
	python -m pytest -q tests

eval:
	python src/eval_runner.py

run:
	python run.py
