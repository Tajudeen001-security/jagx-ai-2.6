"""Offline evaluation utilities for JagX-owned checkpoints only."""
from __future__ import annotations

import json
import re
import string
from pathlib import Path
from typing import Protocol


def format_prompt(prompt: str) -> str:
    return prompt.strip()


def normalise(text: str) -> str:
    text = text.lower().strip()
    text = text.translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\s+", " ", text).strip()


def score_exact(prediction: str, answer: str) -> float:
    return float(bool(normalise(prediction)) and normalise(prediction) == normalise(answer))


def score_contains(prediction: str, answer: str) -> float:
    expected = normalise(answer)
    return float(bool(expected) and expected in normalise(prediction))


class TextAdapter(Protocol):
    name: str
    def generate(self, prompt: str, max_new_tokens: int = 24) -> str: ...


class JagXAdapter:
    def __init__(self, checkpoint: str, tokenizer: str, device: str = "cpu") -> None:
        import torch
        from .config import ModelConfig
        from .model import JagXModel
        from .tokenizer import BPETokenizer

        checkpoint_path, tokenizer_path = Path(checkpoint), Path(tokenizer)
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"JagX checkpoint not found: {checkpoint_path}")
        if not tokenizer_path.exists():
            raise FileNotFoundError(f"JagX tokenizer not found: {tokenizer_path}")
        state = torch.load(checkpoint_path, map_location=device, weights_only=False)
        config = ModelConfig.from_dict(state["model_config"])
        self.model = JagXModel(config).to(device).eval()
        self.model.load_state_dict(state["model"])
        self.tokenizer = BPETokenizer.load(tokenizer_path)
        self.device = device
        self.name = f"jagx-{self.model.num_params()}-params"

    def generate(self, prompt: str, max_new_tokens: int = 24) -> str:
        import torch
        ids = self.tokenizer.encode(format_prompt(prompt), add_bos=True)
        context = torch.tensor([ids[-self.model.cfg.max_seq_len:]], dtype=torch.long, device=self.device)
        with torch.inference_mode():
            output = self.model.generate(
                context, max_new_tokens=min(max_new_tokens, self.model.cfg.max_seq_len - context.size(1)),
                temperature=0.0, top_k=None, eos_id=self.tokenizer.eos_id,
            )
        return self.tokenizer.decode(output[0, context.size(1):].tolist()).strip()


def run_eval(adapter: TextAdapter, eval_set: str, max_new_tokens: int = 24) -> dict:
    dataset = json.loads(Path(eval_set).read_text(encoding="utf-8"))
    output = {
        "benchmark": dataset.get("name", "unnamed"),
        "version": dataset.get("version"),
        "adapter": adapter.name,
        "max_new_tokens": max_new_tokens,
        "splits": {},
    }
    for split_name, split in dataset.get("splits", {}).items():
        if split.get("metric") == "perplexity":
            output["splits"][split_name] = {
                "metric": "perplexity", "status": "not_supported_by_text_generation_adapter",
                "count": len(split.get("items", [])),
            }
            continue
        scores = []
        for item in split.get("items", []):
            prediction = adapter.generate(item["prompt"], max_new_tokens=max_new_tokens)
            metric = split.get("metric", "exact_match")
            score = score_contains(prediction, item["answer"]) if metric == "contains" else score_exact(prediction, item["answer"])
            scores.append(score)
        output["splits"][split_name] = {
            "metric": split.get("metric", "exact_match"), "count": len(scores),
            "score": sum(scores) / len(scores) if scores else 0.0,
            "correct": int(sum(scores)),
        }
    scored = [value["score"] for value in output["splits"].values() if "score" in value]
    output["overall_score"] = sum(scored) / len(scored) if scored else 0.0
    return output


def summarise(results: dict) -> str:
    lines = [
        f"Benchmark: {results.get('benchmark')} ({results.get('version')})",
        f"Model: {results.get('adapter')}",
    ]
    for name, split in results.get("splits", {}).items():
        if "score" in split:
            lines.append(f"{name}: {split['score']:.1%} ({split['correct']}/{split['count']})")
        else:
            lines.append(f"{name}: {split.get('status', 'not scored')}")
    lines.append(f"Overall score: {results.get('overall_score', 0.0):.1%}")
    return "\n".join(lines)
