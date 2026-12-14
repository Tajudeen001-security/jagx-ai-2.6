"""Two-rank CUDA smoke test for JagX's FSDP2 training/checkpoint path.

Run with: make fsdp-smoke GPUS=2
This tiny test validates FSDP2 mechanics, not 2B memory fit.
"""
from __future__ import annotations

import copy
import os
import shutil
import tempfile
from pathlib import Path

import torch
import torch.distributed as dist

from .config import ModelConfig
from .model import JagXModel
from .train import (
    _apply_fsdp2,
    _fsdp_clip_grad_norm,
    _fsdp_load_checkpoint,
    _fsdp_save_checkpoint,
)


def _training_step(model, optimizer, tokens, targets, device) -> float:
    model.train()
    optimizer.zero_grad(set_to_none=True)
    _, loss = model(tokens, targets)
    if not torch.isfinite(loss):
        raise RuntimeError(f"non-finite FSDP2 smoke-test loss: {loss.item()}")
    loss.backward()
    _fsdp_clip_grad_norm(model, max_norm=1.0, device=device)
    optimizer.step()
    return float(loss.detach().float().item())


def _assert_nested_equal(actual, expected, path="optimizer_state") -> None:
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or actual.keys() != expected.keys():
            raise RuntimeError(f"{path}: mapping keys differ after checkpoint restore")
        for key in expected:
            _assert_nested_equal(actual[key], expected[key], f"{path}.{key}")
        return
    if isinstance(expected, (list, tuple)):
        if type(actual) is not type(expected) or len(actual) != len(expected):
            raise RuntimeError(f"{path}: sequence shape differs after checkpoint restore")
        for index, (left, right) in enumerate(zip(actual, expected)):
            _assert_nested_equal(left, right, f"{path}[{index}]")
        return
    if isinstance(expected, torch.Tensor):
        if not isinstance(actual, torch.Tensor) or not torch.equal(actual, expected):
            raise RuntimeError(f"{path}: tensor values differ after checkpoint restore")
        return
    if actual != expected:
        raise RuntimeError(f"{path}: value differs after checkpoint restore")


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("FSDP2 smoke test requires CUDA and NCCL; no CPU fallback.")
    if not dist.is_available() or not dist.is_nccl_available():
        raise RuntimeError("FSDP2 smoke test requires torch.distributed with NCCL.")
    dist.init_process_group(backend="nccl")
    rank, world_size = dist.get_rank(), dist.get_world_size()
    if world_size != 2:
        raise RuntimeError(f"Expected exactly two ranks; received {world_size}.")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)

    shared_dir = [tempfile.mkdtemp(prefix="jagx-fsdp2-smoke-") if rank == 0 else ""]
    dist.broadcast_object_list(shared_dir, src=0)
    out_dir = Path(shared_dir[0])
    checkpoint_dir = out_dir / "checkpoint-step-000001"
    latest_pointer = out_dir / "checkpoint_fsdp_latest.pt"

    try:
        torch.manual_seed(20261214)
        cfg = ModelConfig(
            vocab_size=128, d_model=32, n_layers=2, n_heads=4,
            d_ff=64, max_seq_len=16, dropout=0.0, tie_weights=True,
            gradient_checkpointing=False,
        )
        model = JagXModel(cfg).to(device)
        if model.lm_head.weight is not model.tok_emb.weight:
            raise RuntimeError("Tied embedding/output weight check failed before sharding.")
        model = _apply_fsdp2(model)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        tokens = torch.tensor([[1, 5, 7, 9, 11, 13, 15, 17]], device=device)
        targets = torch.tensor([[5, 7, 9, 11, 13, 15, 17, 19]], device=device)

        first_loss = _training_step(model, optimizer, tokens, targets, device)
        model.eval()
        with torch.no_grad():
            expected, _ = model(tokens)
            expected = expected.float().detach().clone()

        metadata = {
            "step": 1, "world_size": world_size, "model_config": cfg.to_dict(),
            "best_val": first_loss, "best_step": 1, "no_improve": 0,
        }
        _fsdp_save_checkpoint(
            model, optimizer, checkpoint_dir, metadata, latest_pointer, is_best=False
        )
        saved_optimizer_state = copy.deepcopy(optimizer.state_dict())

        _training_step(model, optimizer, tokens, targets, device)
        restored = _fsdp_load_checkpoint(
            model, optimizer, latest_pointer, out_dir, cfg.to_dict(), world_size
        )
        if int(restored["step"]) != 1:
            raise RuntimeError("Checkpoint metadata did not restore the saved step.")

        model.eval()
        with torch.no_grad():
            actual, _ = model(tokens)
            actual = actual.float()
        max_error = (actual - expected).abs().max()
        dist.all_reduce(max_error, op=dist.ReduceOp.MAX)
        if not torch.isfinite(max_error) or float(max_error.item()) > 1e-5:
            raise RuntimeError(f"Checkpoint restore mismatch: max error={max_error.item():.3e}")
        if not optimizer.state:
            raise RuntimeError("Optimizer state was not restored.")
        _assert_nested_equal(optimizer.state_dict(), saved_optimizer_state)
        if rank == 0:
            print(
                "[jagx-fsdp2-smoke] PASS "
                f"world_size={world_size} loss={first_loss:.6f} "
                f"max_restore_error={max_error.item():.3e} "
                "tied_weights=checked optimizer_state=restored"
            )
    finally:
        dist.barrier()
        if rank == 0:
            shutil.rmtree(out_dir, ignore_errors=True)
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
