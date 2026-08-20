# Defaults live in configs/config.yaml. Override per run:
# make eda ARGS="--sample 5"
ARGS ?=

.PHONY: download dataset test lint

download:
	python -m scripts.download

dataset:
	python -m scripts.build_dataset

test:
	python -m pytest

lint:
	flake8 src scripts tests
