"""Native JagX pretraining loop with bf16 autocast and activation checkpointing."""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import signal
import tempfile
import time
import warnings
from contextlib import nullcontext
from pathlib import Path

import numpy as np

from .runtime import configure_threads
configure_threads()

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from .config import ModelConfig, TrainConfig
from .data import batch_iterator, load_shards
from .model import JagXModel
from .tokenizer import BPETokenizer


CHECKPOINT_VERSION = 3
_STOP_REQUESTED = False


def _request_graceful_stop(signum, frame) -> None:
    """Defer SIGINT/SIGTERM shutdown until the next coordinated checkpoint."""
    global _STOP_REQUESTED
    _STOP_REQUESTED = True




def _estimate_fsdp_host_init_bytes(num_params: int, world_size: int,
                                   safety_factor: float = 1.5) -> int:
    """Estimate aggregate host RAM for one FP32 model copy per FSDP rank."""
    if num_params <= 0 or world_size < 2 or safety_factor < 1.0:
        raise ValueError("invalid FSDP host-memory estimate inputs")
    return math.ceil(num_params * 4 * world_size * safety_factor)


def _assert_fsdp2_parameters_on_device(model: torch.nn.Module,
                                       expected_device: torch.device) -> None:
    """Fail early if FSDP2 leaves any model parameter off its assigned GPU."""
    misplaced = []
    parameter_count = 0
    for name, parameter in model.named_parameters():
        parameter_count += 1
        if parameter.device != expected_device:
            misplaced.append(f"{name}={parameter.device}")
            if len(misplaced) == 5:
                break
    if parameter_count == 0:
        raise RuntimeError("FSDP2 model has no parameters after sharding.")
    if misplaced:
        examples = ", ".join(misplaced)
        raise RuntimeError(
            f"FSDP2 parameter placement failed: expected {expected_device}; "
            f"found parameters on other devices ({examples})."
        )


def _fsdp_host_memory_preflight(mcfg: ModelConfig, world_size: int,
                                rank: int = 0) -> None:
    """Refuse CPU-first FSDP initialization when Linux reports insufficient RAM."""
    num_params = mcfg.num_params()
    per_rank_required = math.ceil(num_params * 4 * 1.5)
    required = _estimate_fsdp_host_init_bytes(num_params, world_size)
    if rank == 0:
        print(
            "[jagx] FSDP2 CPU-init RAM estimate: "
            f"{per_rank_required / (1024 ** 3):.2f} GiB per rank; "
            f"{required / (1024 ** 3):.2f} GiB aggregate for {world_size} ranks."
        )
    try:
        with open("/proc/meminfo", "r", encoding="ascii") as handle:
            fields = {}
            for line in handle:
                key, separator, value = line.partition(":")
                if separator and key in {"MemAvailable"}:
                    fields[key] = int(value.strip().split()[0]) * 1024
        available = fields.get("MemAvailable")
    except (OSError, ValueError, IndexError):
        available = None

    if available is None:
        warnings.warn(
            "Could not read /proc/meminfo; CPU-first FSDP initialization may "
            "need about "
            f"{per_rank_required / (1024 ** 3):.2f} GiB per rank "
            f"({required / (1024 ** 3):.2f} GiB aggregate).",
            RuntimeWarning,
        )
        return
    if available < required:
        raise RuntimeError(
            "Insufficient available host RAM for CPU-first FSDP2 initialization: "
            f"{available / (1024 ** 3):.1f} GiB available; estimated requirement "
            f"{required / (1024 ** 3):.2f} GiB aggregate "
            f"({per_rank_required / (1024 ** 3):.2f} GiB per rank, "
            f"{world_size} full FP32 model copies plus 50% headroom)."
        )
    if rank == 0:
        print(
            "[jagx] FSDP2 host-memory preflight passed: "
            f"{available / (1024 ** 3):.2f} GiB available; "
            f"{required / (1024 ** 3):.2f} GiB estimated."
        )


def _apply_fsdp2(model: JagXModel) -> JagXModel:
    """Shard transformer blocks bottom-up using the pinned PyTorch FSDP2 API."""
    try:
        from torch.distributed.fsdp import fully_shard, MixedPrecisionPolicy
    except ImportError as exc:
        raise RuntimeError("FSDP2 requires the pinned PyTorch 2.15 runtime.") from exc
    policy = MixedPrecisionPolicy(
        param_dtype=torch.bfloat16,
        reduce_dtype=torch.float32,
        cast_forward_inputs=True,
    )
    for block in model.blocks:
        fully_shard(block, mp_policy=policy)
    fully_shard(model, mp_policy=policy)
    return model


def _fsdp_clip_grad_norm(model, max_norm: float, device: torch.device) -> torch.Tensor:
    """Clip globally across non-overlapping FSDP2 parameter shards."""
    local_squared_norm = torch.zeros((), device=device, dtype=torch.float64)
    gradients = []
    for parameter in model.parameters():
        if parameter.grad is None:
            continue
        gradient = parameter.grad
        local_gradient = gradient.to_local() if hasattr(gradient, "to_local") else gradient
        gradients.append(local_gradient)
        local_squared_norm += local_gradient.detach().to(torch.float64).pow(2).sum()
    dist.all_reduce(local_squared_norm, op=dist.ReduceOp.SUM)
    total_norm = local_squared_norm.sqrt()
    coefficient = (max_norm / (total_norm + 1e-6)).clamp(max=1.0)
    for gradient in gradients:
        gradient.mul_(coefficient.to(dtype=gradient.dtype))
    return total_norm


def _fsdp_state_dict(model, optimizer):
    from torch.distributed.checkpoint.state_dict import get_state_dict
    return get_state_dict(model, optimizer)


def _fsdp_save_checkpoint(model, optimizer, checkpoint_dir: Path, metadata: dict,
                          latest_pointer: Path, best_pointer: Path | None = None,
                          is_best: bool = False) -> None:
    import torch.distributed.checkpoint as dcp
    model_state, optimizer_state = _fsdp_state_dict(model, optimizer)
    dcp.save(
        {"model": model_state, "optimizer": optimizer_state},
        checkpoint_id=str(checkpoint_dir),
    )
    dist.barrier()
    if dist.get_rank() == 0:
        payload = {**metadata, "checkpoint_dir": checkpoint_dir.name}
        _atomic_torch_save(payload, latest_pointer)
        if is_best and best_pointer is not None:
            _atomic_torch_save(payload, best_pointer)
    dist.barrier()


def _fsdp_load_checkpoint(model, optimizer, pointer: Path, out_dir: Path,
                          expected_model_config: dict, world_size: int) -> dict:
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import set_state_dict
    metadata = torch.load(pointer, map_location="cpu", weights_only=False)
    if metadata.get("model_config") != expected_model_config:
        raise RuntimeError("FSDP checkpoint model_config does not match the active model config.")
    if int(metadata.get("world_size", -1)) != world_size:
        raise RuntimeError("FSDP resume currently requires the original world size to restore per-rank RNG state.")
    model_state, optimizer_state = _fsdp_state_dict(model, optimizer)
    state = {"model": model_state, "optimizer": optimizer_state}
    dcp.load(state, checkpoint_id=str(out_dir / metadata["checkpoint_dir"]))
    set_state_dict(
        model, optimizer,
        model_state_dict=state["model"],
        optim_state_dict=state["optimizer"],
    )
    return metadata


def _capture_rng_state(batch_rng: np.random.Generator, device: torch.device) -> dict:
    state = {
        "python": random.getstate(),
        "numpy_global": np.random.get_state(),
        "numpy_batch": batch_rng.bit_generator.state,
        "torch_cpu": torch.get_rng_state(),
    }
    if device.type == "cuda":
        state["torch_cuda"] = torch.cuda.get_rng_state(device)
    return state


def _restore_rng_state(state: dict, batch_rng: np.random.Generator, device: torch.device) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy_global"])
    batch_rng.bit_generator.state = state["numpy_batch"]
    torch.set_rng_state(state["torch_cpu"])
    if device.type == "cuda" and "torch_cuda" in state:
        torch.cuda.set_rng_state(state["torch_cuda"], device)


def _atomic_torch_save(payload: dict, destination: Path) -> None:
    """Serialize beside the destination, then atomically replace the old file."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=str(destination.parent)
    )
    os.close(fd)
    try:
        torch.save(payload, temporary)
        with open(temporary, "rb") as handle:
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def lr_at(step: int, cfg: TrainConfig) -> float:
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / max(1, cfg.warmup_steps)
    if step >= cfg.max_steps:
        return cfg.min_lr
    progress = (step - cfg.warmup_steps) / max(1, cfg.max_steps - cfg.warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return cfg.min_lr + coeff * (cfg.lr - cfg.min_lr)


def _autocast(device: torch.device, cfg: TrainConfig):
    if cfg.precision == "bf16":
        return torch.autocast(device_type=device.type, dtype=torch.bfloat16)
    return nullcontext()


def _preflight(mcfg: ModelConfig, tcfg: TrainConfig) -> torch.device:
    device = torch.device(tcfg.device)
    params = mcfg.num_params()
    if params >= 1_000_000_000:
        if device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError(
                "JagX 1B+ training requires a CUDA GPU. CPU/laptop training is "
                "limited to smaller development models; no external model fallback exists."
            )
        if tcfg.precision != "bf16" or not torch.cuda.is_bf16_supported():
            raise RuntimeError("JagX 1B+ training requires a CUDA GPU with bfloat16 support.")
        if tcfg.min_cuda_memory_gb <= 0:
            raise RuntimeError("Large-model training must declare min_cuda_memory_gb.")
        free_bytes, total_bytes = torch.cuda.mem_get_info(device)
        free_gib = free_bytes / (1024 ** 3)
        if free_gib < tcfg.min_cuda_memory_gb:
            raise RuntimeError(
                f"Insufficient free GPU memory: {free_gib:.1f} GiB available; "
                f"this run requires at least {tcfg.min_cuda_memory_gb:.1f} GiB free."
            )
    elif device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    return device


@torch.no_grad()
def evaluate(model: JagXModel, val: np.ndarray, mcfg: ModelConfig, tcfg: TrainConfig) -> dict:
    model.eval()
    device = next(model.parameters()).device
    iterator = batch_iterator(val, tcfg.batch_size, mcfg.max_seq_len, seed=12345)
    losses = []
    for _ in range(tcfg.eval_batches):
        x, y = next(iterator)
        x = torch.from_numpy(x).to(device)
        y = torch.from_numpy(y).to(device)
        with _autocast(device, tcfg):
            _, loss = model(x, y)
        losses.append(float(loss.float().item()))
    model.train()
    mean = float(np.mean(losses))
    return {"val_loss": mean, "val_ppl": math.exp(min(mean, 20.0))}


def _train_impl(
    mcfg: ModelConfig,
    tcfg: TrainConfig,
    data_dir: str | Path,
    device: torch.device,
    rank: int = 0,
    world_size: int = 1,
    resume: str | None = None,
) -> dict:
    # Keep model initialization identical on every rank; vary only data sampling.
    torch.manual_seed(tcfg.seed)
    np.random.seed(tcfg.seed + rank)

    data_dir = Path(data_dir)
    train_ids = load_shards(data_dir, "train")
    val_ids = load_shards(data_dir, "val")
    tokenizer = BPETokenizer.load(data_dir / "tokenizer.json")
    if tokenizer.vocab_size != mcfg.vocab_size:
        raise RuntimeError(
            f"Tokenizer vocabulary ({tokenizer.vocab_size}) does not match "
            f"model vocabulary ({mcfg.vocab_size}). Rebuild the corpus tokenizer "
            "with the exact model vocab_size before training."
        )
    if len(train_ids) <= mcfg.max_seq_len + 1 or len(val_ids) <= mcfg.max_seq_len + 1:
        raise RuntimeError(
            f"Training and validation shards must each contain more than "
            f"{mcfg.max_seq_len + 1} tokens before model allocation."
        )
    if len(train_ids) < tcfg.min_train_tokens:
        raise RuntimeError(
            f"Insufficient training tokens: {len(train_ids):,} available; "
            f"this configuration requires at least {tcfg.min_train_tokens:,}. "
            "Expand the audited corpus before starting pretraining."
        )
    if train_ids.max() >= mcfg.vocab_size or val_ids.max() >= mcfg.vocab_size:
        raise RuntimeError("Dataset shard contains token IDs outside the model vocabulary.")

    out = Path(tcfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if rank == 0:
        mcfg.save(out / "model_config.json")
        tcfg.save(out / "train_config.json")
    if world_size > 1:
        dist.barrier()

    strategy = tcfg.distributed_strategy
    n_params = mcfg.num_params()
    if strategy == "fsdp":
        if world_size < 2 or device.type != "cuda":
            raise RuntimeError("FSDP2 training requires torchrun with at least two CUDA ranks.")
        # Keep the full initial model on host RAM; FSDP2 shards parameters onto
        # the CUDA device during fully_shard, avoiding a full-model GPU peak.
        model = _apply_fsdp2(JagXModel(mcfg))
        _assert_fsdp2_parameters_on_device(model, device)
    else:
        model = JagXModel(mcfg).to(device)
    if rank == 0:
        print(f"[jagx] native parameters: {n_params:,}  device={device} precision={tcfg.precision} strategy={strategy} world_size={world_size}")
        print(f"[jagx] train tokens: {len(train_ids):,}  validation tokens: {len(val_ids):,}")
    train_model = model
    if world_size > 1 and strategy == "ddp":
        train_model = DistributedDataParallel(
            model,
            device_ids=[device.index] if device.type == "cuda" else None,
            output_device=device.index if device.type == "cuda" else None,
            broadcast_buffers=False,
        )

    decay, no_decay = [], []
    for _, parameter in model.named_parameters():
        if parameter.requires_grad:
            (decay if parameter.dim() >= 2 else no_decay).append(parameter)
    optimizer = torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": tcfg.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=tcfg.lr,
        betas=(tcfg.beta1, tcfg.beta2),
    )

    start_step = 0
    batch_rng = np.random.default_rng(tcfg.seed + rank)
    iterator = batch_iterator(
        train_ids, tcfg.batch_size, mcfg.max_seq_len, seed=tcfg.seed + rank,
        rng=batch_rng,
    )
    resume_rng_states = None
    checkpoint = None
    if resume:
        if strategy == "fsdp":
            checkpoint = _fsdp_load_checkpoint(
                model, optimizer, Path(resume), out, mcfg.to_dict(), world_size
            )
        else:
            checkpoint = torch.load(resume, map_location=device, weights_only=False)
            version = int(checkpoint.get("checkpoint_version", 1))
            if version > CHECKPOINT_VERSION:
                raise RuntimeError(
                    f"Checkpoint version {version} is newer than this JagX trainer "
                    f"(supports through {CHECKPOINT_VERSION})."
                )
            if checkpoint.get("model_config") != mcfg.to_dict():
                raise RuntimeError("Resume checkpoint model_config does not match the active model config.")
            model.load_state_dict(checkpoint["model"])
            optimizer.load_state_dict(checkpoint["optimizer"])
        start_step = int(checkpoint["step"]) + 1
        resume_rng_states = checkpoint.get("rng_states")
        if rank == 0:
            print(f"[jagx] resumed from {resume} at step {start_step}")
    if resume_rng_states:
        saved_world_size = int(checkpoint.get("world_size", len(resume_rng_states)))
        if saved_world_size != world_size or len(resume_rng_states) != world_size:
            raise RuntimeError(
                f"Checkpoint world_size is {saved_world_size}, but this run uses "
                f"{world_size}; resume with the original number of ranks."
            )
        _restore_rng_state(resume_rng_states[rank], batch_rng, device)
    elif resume and rank == 0:
        print("[jagx] legacy checkpoint: RNG state unavailable; continuing with seeded sampler state")
    history: list[dict] = []
    started = time.time()
    model.train()
    best_val = float(checkpoint.get("best_val", float("inf"))) if checkpoint else float("inf")
    best_step = int(checkpoint.get("best_step", 0)) if checkpoint else 0
    no_improve = int(checkpoint.get("no_improve", 0)) if checkpoint else 0
    final_step = 0

    for step in range(start_step, tcfg.max_steps):
        learning_rate = lr_at(step, tcfg)
        for group in optimizer.param_groups:
            group["lr"] = learning_rate
        optimizer.zero_grad(set_to_none=True)
        accumulated_loss = 0.0

        for micro_step in range(tcfg.grad_accum):
            x, y = next(iterator)
            x = torch.from_numpy(x).to(device)
            y = torch.from_numpy(y).to(device)
            sync_context = (
                train_model.no_sync()
                if world_size > 1 and strategy == "ddp" and micro_step < tcfg.grad_accum - 1
                else nullcontext()
            )
            with sync_context:
                with _autocast(device, tcfg):
                    _, loss = train_model(x, y)
                (loss / tcfg.grad_accum).backward()
            accumulated_loss += loss.detach().float().item() / tcfg.grad_accum

        if strategy == "fsdp":
            _fsdp_clip_grad_norm(model, tcfg.grad_clip, device)
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.grad_clip)
        optimizer.step()

        if rank == 0 and (step % tcfg.log_interval == 0 or step == tcfg.max_steps - 1):
            elapsed = time.time() - started
            print(
                f"[jagx] step {step:6d}/{tcfg.max_steps} loss {accumulated_loss:.4f} "
                f"lr {learning_rate:.2e} elapsed {elapsed:.1f}s"
            )
            history.append({"step": step, "train_loss": accumulated_loss, "lr": learning_rate})

        if ((step + 1) % tcfg.eval_interval == 0
                or step == tcfg.max_steps - 1
                or _STOP_REQUESTED):
            local_rng_state = _capture_rng_state(batch_rng, device)
            if world_size > 1:
                gathered_rng_states = [None for _ in range(world_size)]
                dist.all_gather_object(gathered_rng_states, local_rng_state)
            else:
                gathered_rng_states = [local_rng_state]
            should_stop = False
            is_best = False
            metrics = evaluate(model, val_ids, mcfg, tcfg) if strategy == "fsdp" or rank == 0 else None
            if rank == 0:
                print(f"[jagx] evaluation @ {step}: {metrics}")
                history.append({"step": step, **metrics})
                is_best = metrics["val_loss"] < best_val
                requested_stop = _STOP_REQUESTED
                if is_best:
                    best_val = metrics["val_loss"]
                    best_step = step
                    no_improve = 0
                else:
                    no_improve += 1
                    should_stop = bool(
                        tcfg.early_stop_patience
                        and no_improve >= tcfg.early_stop_patience
                    )
                    if requested_stop:
                        should_stop = True
                        print("[jagx] graceful stop requested; saving a resumable checkpoint")
                    if should_stop and not requested_stop:
                        print(f"[jagx] early stop: validation plateau (best {best_val:.4f} at {best_step})")
                if requested_stop:
                    should_stop = True
                    print("[jagx] graceful stop requested; checkpoint saved before exit")
                if strategy == "ddp" or world_size == 1:
                    checkpoint = {
                        "checkpoint_version": CHECKPOINT_VERSION,
                        "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "step": step,
                        "model_config": mcfg.to_dict(),
                        "train_config": tcfg.to_dict(),
                        "world_size": world_size,
                        "rng_states": gathered_rng_states,
                        "best_val": best_val,
                        "best_step": best_step,
                        "no_improve": no_improve,
                    }
                    _atomic_torch_save(checkpoint, out / "checkpoint.pt")
                    if is_best:
                        _atomic_torch_save(
                            {"checkpoint_version": CHECKPOINT_VERSION,
                             "model": model.state_dict(), "model_config": mcfg.to_dict(),
                             "train_config": tcfg.to_dict(), "step": step},
                            out / "checkpoint_best.pt",
                        )
            if strategy == "fsdp":
                flags = torch.tensor([int(should_stop), int(is_best)], device=device, dtype=torch.int32)
                dist.broadcast(flags, src=0)
                should_stop, is_best = bool(flags[0].item()), bool(flags[1].item())
                checkpoint_dir = out / f"checkpoint_fsdp_step_{step:012d}"
                metadata = {
                    "checkpoint_version": CHECKPOINT_VERSION,
                    "step": step,
                    "model_config": mcfg.to_dict(),
                    "train_config": tcfg.to_dict(),
                    "world_size": world_size,
                    "rng_states": gathered_rng_states,
                    "best_val": best_val,
                    "best_step": best_step,
                    "no_improve": no_improve,
                }
                _fsdp_save_checkpoint(
                    model, optimizer, checkpoint_dir, metadata,
                    out / "checkpoint_fsdp_latest.pt",
                    out / "checkpoint_fsdp_best.pt",
                    is_best=is_best,
                )
            elif world_size > 1:
                stop_flag = torch.tensor([1 if should_stop or _STOP_REQUESTED else 0], device=device, dtype=torch.int32)
                dist.broadcast(stop_flag, src=0)
                should_stop = bool(stop_flag.item())
            if should_stop:
                break

    if strategy == "fsdp":
        best_pointer = out / "checkpoint_fsdp_best.pt"
        if best_pointer.exists():
            best = _fsdp_load_checkpoint(
                model, optimizer, best_pointer, out, mcfg.to_dict(), world_size
            )
            final_step = int(best["step"])
        final_metrics = evaluate(model, val_ids, mcfg, tcfg)
    else:
        if rank != 0:
            if world_size > 1:
                dist.barrier()
            return {"rank": rank, "status": "training_complete"}
        if (out / "checkpoint_best.pt").exists():
            best = torch.load(out / "checkpoint_best.pt", map_location=device, weights_only=False)
            model.load_state_dict(best["model"])
            final_step = best["step"]
        final_metrics = evaluate(model, val_ids, mcfg, tcfg)

    if rank != 0:
        if world_size > 1:
            dist.barrier()
        return {"rank": rank, "status": "training_complete"}

    (out / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    summary = {
        "params": n_params, "steps": tcfg.max_steps, "best_step": final_step,
        "wall_seconds": round(time.time() - started, 1),
        "final": final_metrics, "device": str(device), "precision": tcfg.precision,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[jagx] complete: {summary}")
    if world_size > 1:
        dist.barrier()
    return summary


def train(
    mcfg: ModelConfig,
    tcfg: TrainConfig,
    data_dir: str | Path,
    resume: str | None = None,
) -> dict:
    """Train on one device or under torchrun with DistributedDataParallel."""
    global _STOP_REQUESTED
    _STOP_REQUESTED = False
    previous_signal_handlers = {}
    for signum in (signal.SIGINT, signal.SIGTERM):
        previous_signal_handlers[signum] = signal.getsignal(signum)
        signal.signal(signum, _request_graceful_stop)

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    initialized_here = False
    if world_size > 1:
        if not dist.is_available():
            raise RuntimeError("This PyTorch build does not include distributed training support.")
        if tcfg.device.startswith("cuda"):
            if not torch.cuda.is_available():
                raise RuntimeError("torchrun requested CUDA distributed training, but CUDA is unavailable.")
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
            backend = "nccl"
        else:
            device = torch.device(tcfg.device)
            backend = "gloo"
        if not dist.is_initialized():
            dist.init_process_group(backend=backend, init_method="env://")
            initialized_here = True
    else:
        device = torch.device(tcfg.device)
    try:
        _preflight(mcfg, TrainConfig(**{**tcfg.to_dict(), "device": str(device)}))
        if tcfg.distributed_strategy == "fsdp":
            _fsdp_host_memory_preflight(mcfg, world_size, rank=rank)
        return _train_impl(mcfg, tcfg, data_dir, device, rank, world_size, resume=resume)
    finally:
        for signum, previous_handler in previous_signal_handlers.items():
            signal.signal(signum, previous_handler)
        if initialized_here and dist.is_initialized():
            dist.destroy_process_group()


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a native JagX model from scratch")
    parser.add_argument("--config", default="configs/nano.json")
    parser.add_argument("--data-dir", default="data/processed")
    parser.add_argument("--resume", default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    model_config = ModelConfig.from_dict(config.get("model", {}))
    train_config = TrainConfig(**config.get("train", {}))
    if args.max_steps is not None:
        train_config.max_steps = args.max_steps
    train(model_config, train_config, args.data_dir, resume=args.resume)


if __name__ == "__main__":
    main()
