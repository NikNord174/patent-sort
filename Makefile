# Defaults live in configs/config.yaml. Override per run:
# make eda ARGS="--sample 5"
ARGS ?=

.PHONY: download dataset eda evaluate test lint

download:
	python -m scripts.download

dataset:
	python -m scripts.build_dataset

eda:
	python -m scripts.eda $(ARGS)

evaluate:
	python -m scripts.evaluate $(ARGS)

test:
	python -m pytest

lint:
	flake8 src scripts tests
