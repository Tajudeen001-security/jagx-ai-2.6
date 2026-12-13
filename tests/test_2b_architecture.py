import json
from pathlib import Path

import pytest

from jagx.config import ModelConfig, TrainConfig
from jagx.train import _preflight


def test_jagx_2b_config_is_exact_native_target():
    path = Path("configs/jagx-2b-native.json")
    config = json.loads(path.read_text(encoding="utf-8"))
    model = ModelConfig.from_dict(config["model"])
    assert model.num_params() == 2_013_382_656
    assert model.gradient_checkpointing is True
    assert config["train"]["precision"] == "bf16"
    assert config["train"]["device"] == "cuda"


def test_2b_training_refuses_cpu_before_allocating_model():
    model = ModelConfig(
        vocab_size=65536, d_model=2048, n_layers=28, n_heads=16,
        d_ff=8192, max_seq_len=2048, gradient_checkpointing=True,
    )
    train = TrainConfig(device="cpu", precision="fp32")
    with pytest.raises(RuntimeError, match="requires a CUDA GPU"):
        _preflight(model, train)


def test_training_config_rejects_unknown_precision():
    with pytest.raises(ValueError, match="precision"):
        TrainConfig(precision="fp16")


def test_model_config_rejects_invalid_rope_head_dimension():
    with pytest.raises(ValueError, match="divisible"):
        ModelConfig(d_model=30, n_heads=4)
