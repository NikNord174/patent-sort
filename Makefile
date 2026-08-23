# Defaults live in configs/config.yaml. Override per run:
# make eda ARGS="--sample 5"
ARGS ?=

.PHONY: download dataset eda evaluate calibrate test lint

download:
	python -m scripts.download

dataset:
	python -m scripts.build_dataset

eda:
	python -m scripts.eda $(ARGS)

evaluate:
	python -m scripts.evaluate $(ARGS)

calibrate:
	python -m scripts.calibrate $(ARGS)

test:
	python -m pytest

lint:
	flake8 src scripts tests
