"""Training loop: cosine LR with warmup, grad clipping, checkpointing, eval.

Run with:
    python -m jagx.train --config configs/nano.json
or via the Makefile: ``make train``.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from .runtime import configure_threads

configure_threads()

import torch  # noqa: E402

from .config import ModelConfig, TrainConfig  # noqa: E402
from .data import batch_iterator, load_shard
from .model import JagXModel


def lr_at(step: int, cfg: TrainConfig) -> float:
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / max(1, cfg.warmup_steps)
    if step >= cfg.max_steps:
        return cfg.min_lr
    progress = (step - cfg.warmup_steps) / max(1, cfg.max_steps - cfg.warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return cfg.min_lr + coeff * (cfg.lr - cfg.min_lr)


@torch.no_grad()
def evaluate(model: JagXModel, val: np.ndarray, mcfg: ModelConfig, tcfg: TrainConfig) -> dict:
    model.eval()
    it = batch_iterator(val, tcfg.batch_size, mcfg.max_seq_len, seed=12345)
    losses = []
    for _ in range(tcfg.eval_batches):
        x, y = next(it)
        _, loss = model(torch.from_numpy(x), torch.from_numpy(y))
        losses.append(float(loss))
    model.train()
    mean = float(np.mean(losses))
    return {"val_loss": mean, "val_ppl": math.exp(min(mean, 20.0))}


def train(
    mcfg: ModelConfig,
    tcfg: TrainConfig,
    data_dir: str | Path,
    resume: str | None = None,
) -> dict:
    torch.manual_seed(tcfg.seed)
    np.random.seed(tcfg.seed)

    data_dir = Path(data_dir)
    train_ids = load_shard(data_dir / "train.bin")
    val_ids = load_shard(data_dir / "val.bin")

    out = Path(tcfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    mcfg.save(out / "model_config.json")
    tcfg.save(out / "train_config.json")

    model = JagXModel(mcfg).to(tcfg.device)
    n_params = model.num_params()
    print(f"[jagx] model params: {n_params:,}  device={tcfg.device}")
    print(f"[jagx] train tokens: {train_ids.size:,}  val tokens: {val_ids.size:,}")

    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (decay if p.dim() >= 2 else no_decay).append(p)
    optimizer = torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": tcfg.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=tcfg.lr,
        betas=(tcfg.beta1, tcfg.beta2),
    )

    start_step = 0
    if resume:
        ckpt = torch.load(resume, map_location=tcfg.device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_step = ckpt["step"] + 1
        print(f"[jagx] resumed from {resume} at step {start_step}")

    it = batch_iterator(train_ids, tcfg.batch_size, mcfg.max_seq_len, seed=tcfg.seed)
    history: list[dict] = []
    t0 = time.time()
    model.train()
    best_val = float("inf")
    best_step = 0
    no_improve = 0
    final_step = 0

    for step in range(start_step, tcfg.max_steps):
        lr = lr_at(step, tcfg)
        for g in optimizer.param_groups:
            g["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        for _ in range(tcfg.grad_accum):
            x, y = next(it)
            _, loss = model(torch.from_numpy(x), torch.from_numpy(y))
            (loss / tcfg.grad_accum).backward()
            accum_loss += loss.detach().item() / tcfg.grad_accum
        torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.grad_clip)
        optimizer.step()

        if step % tcfg.log_interval == 0 or step == tcfg.max_steps - 1:
            elapsed = time.time() - t0
            print(
                f"[jagx] step {step:5d}/{tcfg.max_steps}  loss {accum_loss:.4f}  "
                f"lr {lr:.2e}  {elapsed:6.1f}s"
            )
            history.append({"step": step, "train_loss": accum_loss, "lr": lr})

        if (step + 1) % tcfg.eval_interval == 0 or step == tcfg.max_steps - 1:
            metrics = evaluate(model, val_ids, mcfg, tcfg)
            print(f"[jagx] eval @ {step}: {metrics}")
            history.append({"step": step, **metrics})
            torch.save(
                {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "step": step,
                    "model_config": mcfg.to_dict(),
                    "train_config": tcfg.to_dict(),
                },
                out / "checkpoint.pt",
            )
            # Keep a copy of the best-val checkpoint and stop on plateau.
            if metrics["val_loss"] < best_val:
                best_val = metrics["val_loss"]
                best_step = step
                no_improve = 0
                torch.save(
                    {
                        "model": model.state_dict(),
                        "model_config": mcfg.to_dict(),
                        "train_config": tcfg.to_dict(),
                        "step": step,
                    },
                    out / "checkpoint_best.pt",
                )
            else:
                no_improve += 1
                if tcfg.early_stop_patience and no_improve >= tcfg.early_stop_patience:
                    print(f"[jagx] early stop at step {step}: val_loss plateaued "
                          f"(best {best_val:.4f} @ {best_step})")
                    break

    # Ship the best-val weights, not the last step's.
    if (out / "checkpoint_best.pt").exists():
        best = torch.load(out / "checkpoint_best.pt", map_location=tcfg.device)
        torch.save(
            {
                "model": best["model"],
                "optimizer": optimizer.state_dict(),
                "step": best["step"],
                "model_config": mcfg.to_dict(),
                "train_config": tcfg.to_dict(),
            },
            out / "checkpoint.pt",
        )
        model.load_state_dict(best["model"])
        final_step = best["step"]
    (out / "history.json").write_text(json.dumps(history, indent=2))
    final = evaluate(model, val_ids, mcfg, tcfg)
    summary = {
        "params": n_params,
        "steps": tcfg.max_steps,
        "best_step": final_step,
        "wall_seconds": round(time.time() - t0, 1),
        "final": final,
        "device": tcfg.device,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[jagx] done: {summary}")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Train JagX AI 2.6 (nano baseline)")
    ap.add_argument("--config", default="configs/nano.json")
    ap.add_argument("--data-dir", default="data/processed")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--max-steps", type=int, default=None)
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text())
    mcfg = ModelConfig.from_dict(cfg.get("model", {}))
    tcfg = TrainConfig(**cfg.get("train", {}))
    if args.max_steps is not None:
        tcfg.max_steps = args.max_steps
    train(mcfg, tcfg, args.data_dir, resume=args.resume)


if __name__ == "__main__":
    main()
