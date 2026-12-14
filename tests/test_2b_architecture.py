import json
from pathlib import Path

import numpy as np
import pytest
import torch

from jagx.config import ModelConfig, TrainConfig
from jagx.train import _preflight, train
from jagx.tokenizer import BPETokenizer


def test_jagx_2b_config_is_exact_native_target():
    path = Path("configs/jagx-2b-native.json")
    config = json.loads(path.read_text(encoding="utf-8"))
    model = ModelConfig.from_dict(config["model"])
    assert model.num_params() == 2_013_382_656
    assert model.gradient_checkpointing is True
    assert config["train"]["precision"] == "bf16"
    assert config["train"]["device"] == "cuda"
    assert config["train"]["min_train_tokens"] == 40_000_000_000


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


def test_training_rejects_tokenizer_vocab_mismatch_before_model_allocation(tmp_path):
    tokenizer = BPETokenizer.train(["JagX native model test corpus. " * 20], vocab_size=300)
    tokenizer.save(tmp_path / "tokenizer.json")
    np.full(64, 1, dtype=np.uint16).tofile(tmp_path / "train.bin")
    np.full(64, 1, dtype=np.uint16).tofile(tmp_path / "val.bin")
    model = ModelConfig(vocab_size=512, d_model=32, n_layers=2, n_heads=4,
                        d_ff=64, max_seq_len=8)
    train_config = TrainConfig(device="cpu", batch_size=1, max_steps=1,
                               eval_interval=1, eval_batches=1, log_interval=1)
    with pytest.raises(RuntimeError, match="Tokenizer vocabulary"):
        train(model, train_config, tmp_path)


def test_training_rejects_small_corpus_before_model_allocation(tmp_path):
    tokenizer = BPETokenizer.train(["JagX native model test corpus. " * 20], vocab_size=300)
    tokenizer.save(tmp_path / "tokenizer.json")
    np.full(64, 1, dtype=np.uint16).tofile(tmp_path / "train.bin")
    np.full(64, 1, dtype=np.uint16).tofile(tmp_path / "val.bin")
    model = ModelConfig(vocab_size=tokenizer.vocab_size, d_model=32, n_layers=2,
                        n_heads=4, d_ff=64, max_seq_len=8)
    train_config = TrainConfig(device="cpu", batch_size=1, max_steps=1,
                               eval_interval=1, eval_batches=1, log_interval=1,
                               min_train_tokens=1000)
    with pytest.raises(RuntimeError, match="Insufficient training tokens"):
        train(model, train_config, tmp_path)


def test_training_config_accepts_fsdp2_strategy():
    config = TrainConfig(distributed_strategy="fsdp")
    assert config.distributed_strategy == "fsdp"


def test_training_config_rejects_unknown_distributed_strategy():
    with pytest.raises(ValueError, match="distributed_strategy"):
        TrainConfig(distributed_strategy="zero")



def test_fsdp_host_init_memory_estimate_includes_world_size_and_headroom():
    from jagx.train import _estimate_fsdp_host_init_bytes

    one_rank = _estimate_fsdp_host_init_bytes(1_000, 2)
    two_ranks = _estimate_fsdp_host_init_bytes(1_000, 4)
    assert one_rank == 12_000
    assert two_ranks == 24_000


def test_fsdp_host_init_memory_estimate_rejects_invalid_inputs():
    from jagx.train import _estimate_fsdp_host_init_bytes

    with pytest.raises(ValueError, match="invalid"):
        _estimate_fsdp_host_init_bytes(0, 2)
    with pytest.raises(ValueError, match="invalid"):
        _estimate_fsdp_host_init_bytes(1_000, 1)



def test_fsdp2_parameter_device_check_accepts_expected_device():
    from jagx.train import _assert_fsdp2_parameters_on_device

    model = torch.nn.Linear(4, 4)
    _assert_fsdp2_parameters_on_device(model, torch.device("cpu"))


def test_fsdp2_parameter_device_check_rejects_misplaced_parameters():
    from jagx.train import _assert_fsdp2_parameters_on_device

    model = torch.nn.Linear(4, 4, device="meta")
    with pytest.raises(RuntimeError, match="parameter placement failed"):
        _assert_fsdp2_parameters_on_device(model, torch.device("cpu"))
