"""Model and training configuration dataclasses."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any


@dataclass
class ModelConfig:
    vocab_size: int = 4096
    d_model: int = 192
    n_layers: int = 4
    n_heads: int = 6
    d_ff: int = 768
    max_seq_len: int = 256
    dropout: float = 0.1
    tie_weights: bool = True
    norm_eps: float = 1e-5
    gradient_checkpointing: bool = False

    def __post_init__(self) -> None:
        if min(self.vocab_size, self.d_model, self.n_layers, self.n_heads, self.d_ff, self.max_seq_len) <= 0:
            raise ValueError("model dimensions must be positive")
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if (self.d_model // self.n_heads) % 2 != 0:
            raise ValueError("attention head dimension must be even for RoPE")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")

    def num_params(self) -> int:
        """Return the exact parameter count for JagXModel's current architecture."""
        embedding = self.vocab_size * self.d_model
        attention_per_layer = 4 * self.d_model * self.d_model
        mlp_per_layer = 3 * self.d_model * self.d_ff
        norms_per_layer = 2 * self.d_model
        final_norm = self.d_model
        output_head = 0 if self.tie_weights else self.vocab_size * self.d_model
        return (
            embedding
            + self.n_layers * (attention_per_layer + mlp_per_layer + norms_per_layer)
            + final_norm
            + output_head
        )

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "ModelConfig":
        allowed = {field.name for field in fields(cls)}
        return cls(**{key: value for key, value in values.items() if key in allowed})

    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")


@dataclass
class TrainConfig:
    seed: int = 1337
    batch_size: int = 16
    grad_accum: int = 1
    max_steps: int = 700
    lr: float = 0.003
    min_lr: float = 0.0003
    warmup_steps: int = 70
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    eval_interval: int = 100
    eval_batches: int = 8
    log_interval: int = 20
    early_stop_patience: int = 3
    device: str = "cpu"
    out_dir: str = "runs/jagx-nano-2.6m"
    precision: str = "fp32"
    min_cuda_memory_gb: float = 0.0
    min_train_tokens: int = 0
    distributed_strategy: str = "ddp"

    def __post_init__(self) -> None:
        if self.precision not in {"fp32", "bf16"}:
            raise ValueError("precision must be fp32 or bf16")
        if self.distributed_strategy not in {"ddp", "fsdp"}:
            raise ValueError("distributed_strategy must be ddp or fsdp")
        if self.min_cuda_memory_gb < 0:
            raise ValueError("min_cuda_memory_gb cannot be negative")
        if self.min_train_tokens < 0:
            raise ValueError("min_train_tokens cannot be negative")
        if min(self.batch_size, self.grad_accum, self.max_steps, self.eval_interval, self.eval_batches, self.log_interval) <= 0:
            raise ValueError("training counts must be positive")

    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
