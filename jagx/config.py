"""Model and training configuration objects.

Everything is a plain dataclass so a run can be reproduced from a single JSON
file written next to the checkpoint.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class ModelConfig:
    """Decoder-only transformer configuration.

    The default is the ``jagx-nano-2.6m`` preset: ~3.1M parameters, small
    enough to train to convergence on a single CPU core in minutes. It is a
    *baseline that actually runs*, not a 2.6-class model — see
    docs/WHAT_IS_NOT_DONE.md.
    """

    vocab_size: int = 4096
    d_model: int = 192
    n_layers: int = 4
    n_heads: int = 6
    d_ff: int = 768
    max_seq_len: int = 256
    dropout: float = 0.0
    tie_weights: bool = True
    norm_eps: float = 1e-5

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
            )

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ModelConfig":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "ModelConfig":
        return cls.from_dict(json.loads(Path(path).read_text()))

    def num_params(self) -> int:
        """Analytic parameter count (excludes buffers)."""
        emb = self.vocab_size * self.d_model
        per_layer = (
            4 * self.d_model * self.d_model  # q, k, v, o
            + 3 * self.d_model * self.d_ff  # SwiGLU: gate, up, down
            + 2 * self.d_model  # two RMSNorm gains
        )
        head = 0 if self.tie_weights else self.vocab_size * self.d_model
        return emb + self.n_layers * per_layer + head + self.d_model


@dataclass
class TrainConfig:
    """Training hyper-parameters."""

    seed: int = 1337
    batch_size: int = 16
    grad_accum: int = 1
    max_steps: int = 1500
    lr: float = 3e-3
    min_lr: float = 3e-4
    warmup_steps: int = 100
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    eval_interval: int = 250
    eval_batches: int = 8
    log_interval: int = 20
    device: str = "cpu"
    out_dir: str = "runs/jagx-nano-2.6m"

    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))
