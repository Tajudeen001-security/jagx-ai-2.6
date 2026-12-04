.PHONY: help install data train eval serve test pipeline clean local-doctor local-chat local-serve local-train train-laptop

PY ?= python3
CONFIG ?= configs/nano.json
DATA_DIR ?= data/processed
CORPUS ?=

help:
	@echo "JagX Intelligence — local-first training and inference"
	@echo "  make install       install Python dependencies"
	@echo "  make data          prepare a synthetic smoke-test corpus (offline)"
	@echo "  make train         train the configured JagX model locally"
	@echo "  make local-train CORPUS='data/*.txt'  train from your own local text files"\n\t@echo "  make train-laptop   train the 12M JagX laptop preset"
	@echo "  make eval          run the local JagX benchmark"
	@echo "  make serve         start the inference server"
	@echo "  make local-doctor  inspect laptop resources and local model files"
	@echo "  make local-chat    start offline terminal chat"
	@echo "  make local-serve   start loopback-only local browser server"
	@echo "  make test          run the test suite"
	@echo "  make pipeline      synthetic data -> train -> eval"
	@echo "  make clean         remove generated training artifacts"

install:
	$(PY) -m pip install -r requirements.txt

data:
	$(PY) -m jagx.prepare --source synthetic --out $(DATA_DIR)

train:
	$(PY) -m jagx.train --config $(CONFIG) --data-dir $(DATA_DIR)

local-train:
	@if [ -z "$(CORPUS)" ]; then echo "Usage: make local-train CORPUS='path/to/file.txt [more.txt]'"; exit 2; fi
	$(PY) -m jagx.prepare --source file --input $(CORPUS) --out $(DATA_DIR)
	$(PY) -m jagx.train --config $(CONFIG) --data-dir $(DATA_DIR)

eval:
	$(PY) -m jagx.benchmark --adapter jagx

serve:
	$(PY) -m uvicorn jagx.server:app --host 127.0.0.1 --port 8000

local-doctor:
	$(PY) -m jagx.local --doctor

local-chat:
	$(PY) -m jagx.local --chat

local-serve:
	$(PY) -m jagx.local --serve

test:
	$(PY) -m pytest -q

pipeline: data train eval
	@echo "JagX local training pipeline complete."

clean:
	rm -rf runs data/processed eval/results .pytest_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
