.PHONY: help install data train eval serve test pipeline clean local-doctor local-chat local-serve

PY ?= python3

help:
	@echo "JagX AI 2.6"
	@echo "  make install   install pinned dependencies"
	@echo "  make data      build the tokenizer + token shards"
	@echo "  make train     train the nano baseline"
	@echo "  make eval      run the benchmark on the trained model"
	@echo "  make serve     start the inference server on :8000"\n\t@echo "  make local-doctor  inspect laptop resources and local model files"\n\t@echo "  make local-chat    start offline terminal chat"\n\t@echo "  make local-serve   start loopback-only local browser server"
	@echo "  make test      run the test suite"
	@echo "  make pipeline  data -> train -> eval (one command, end to end)"
	@echo "  make clean     remove generated artifacts"

install:
	$(PY) -m pip install -r requirements.txt

data:
	$(PY) -m jagx.prepare --source synthetic --out data/processed

train:
	$(PY) -m jagx.train --config configs/nano.json --data-dir data/processed

eval:
	$(PY) -m jagx.benchmark --adapter jagx

serve:
	$(PY) -m uvicorn jagx.server:app --host 0.0.0.0 --port 8000

test:
	$(PY) -m pytest -q

pipeline: data train eval
	@echo "JagX AI 2.6 pipeline complete."

clean:
	rm -rf runs data/processed eval/results .pytest_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
