.PHONY: tool-registry help install data train eval serve test pipeline clean local-doctor local-chat local-serve local-train train-laptop audit-corpus validate-corpus own-train dev-web dev-python workstation-tools multilingual-data multilingual-train train-2b

PY ?= python3
CONFIG ?= configs/nano.json
DATA_DIR ?= data/processed
CORPUS ?=
LANGUAGE ?=
SOURCE ?=
LICENSE ?=
MANIFEST ?= data/manifest.json
MANIFESTS ?=
LANGUAGE_CHAR_BUDGET ?= 25000
VOCAB_SIZE ?= 4096
CHECKPOINT ?= runs/jagx-nano-2.6m/checkpoint.pt
TOKENIZER ?= $(DATA_DIR)/tokenizer.json

help:
	@echo "JagX Intelligence — local-first training and inference"
	@echo "  make install       install Python dependencies"
	@echo "  make data          prepare a synthetic smoke-test corpus (offline)"
	@echo "  make train         train the configured JagX model locally"
	@echo "  make local-train CORPUS=...  train from your own local text files"
	@echo "  make own-train CORPUS=... LANGUAGE=yo SOURCE=... LICENSE=...  full audited training"
	@echo "  make eval          run the local JagX benchmark"
	@echo "  make serve         start the inference server"
	@echo "  make local-doctor  inspect laptop resources and local model files"
	@echo "  make local-chat    start offline terminal chat"
	@echo "  make local-serve   start loopback-only local browser server"
	@echo "  make dev-web NAME=my-site  create offline website starter"
	@echo "  make dev-python NAME=my-tool  create offline Python starter"
	@echo "  make multilingual-data MANIFESTS='yo.json ha.json ig.json'  build balanced language shards"
	@echo "  make multilingual-train MANIFESTS='...'  prepare and train the selected native model"
	@echo "  make train-2b DATA_DIR=data/processed/multilingual  train 2B on qualified GPU hardware"
	@echo "  make workstation-tools  detect local creative/developer tools"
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

audit-corpus:
	@if [ -z "$(CORPUS)" ] || [ -z "$(LANGUAGE)" ] || [ -z "$(SOURCE)" ] || [ -z "$(LICENSE)" ]; then echo "Set CORPUS, LANGUAGE, SOURCE, and LICENSE"; exit 2; fi
	$(PY) -m jagx.dataset_audit create --input $(CORPUS) --language "$(LANGUAGE)" --source "$(SOURCE)" --license "$(LICENSE)" --out $(MANIFEST)

validate-corpus:
	$(PY) -m jagx.dataset_audit validate --manifest $(MANIFEST)

multilingual-data:
	@if [ -z "$(MANIFESTS)" ]; then echo "Set MANIFESTS to audited JSON manifest paths"; exit 2; fi
	$(PY) -m jagx.multilingual --manifest $(MANIFESTS) --out $(DATA_DIR) --max-chars-per-language $(LANGUAGE_CHAR_BUDGET) --vocab-size $(VOCAB_SIZE)

multilingual-train: multilingual-data
	$(PY) -m jagx.train --config $(CONFIG) --data-dir $(DATA_DIR)
	$(PY) -m jagx.benchmark --checkpoint $(CHECKPOINT) --tokenizer $(TOKENIZER)

train-2b:
	$(PY) -m jagx.train --config configs/jagx-2b-native.json --data-dir $(DATA_DIR)
	$(PY) -m jagx.benchmark --checkpoint runs/jagx-2b-native/checkpoint.pt --tokenizer $(DATA_DIR)/tokenizer.json --device cuda

own-train: audit-corpus validate-corpus
	$(PY) -m jagx.prepare --source file --input $(CORPUS) --out $(DATA_DIR)
	$(PY) -m jagx.train --config $(CONFIG) --data-dir $(DATA_DIR)
	$(PY) -m jagx.benchmark --checkpoint $(CHECKPOINT) --tokenizer $(TOKENIZER)

workstation-tools:
	$(PY) -m jagx.workstation tools

tool-registry:
	$(PY) -m jagx.tool_registry tools.list

game-godot:
	$(PY) -m jagx.gamekit --workspace ./projects $(NAME)

eval:
	$(PY) -m jagx.benchmark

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
