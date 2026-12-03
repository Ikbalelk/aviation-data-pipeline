export PYTHONPATH := src

install:
	pip install -r requirements.txt

sample:
	python -m flight_pipeline.pipeline --sample

bts:
	python -m flight_pipeline.pipeline --bts $(MONTHS)

figures:
	python -m flight_pipeline.report

test:
	pytest -q

.PHONY: install sample bts figures test
