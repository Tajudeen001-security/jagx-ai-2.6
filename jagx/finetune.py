"""LoRA fine-tuning of an open-weight base model — the realistic scale-up path.

A 2.6-class model cannot be trained from scratch on a laptop. The honest ladder
is: (1) this nano baseline to prove the stack, (2) LoRA fine-tune an open base
on your data, (3) full fine-tune / continued pre-training on rented GPUs.

This script implements step (2). It needs ``requirements-hf.txt`` and enough
RAM/VRAM for the base model you pick.

    python -m jagx.finetune \
        --base Qwen/Qwen2.5-0.5B-Instruct \
        --data data/processed/sft.jsonl \
        --out runs/jagx-lora \
        --epochs 1

Data format: JSONL, one object per line:
    {"prompt": "...", "response": "..."}
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_jsonl(path: str | Path) -> list[dict]:
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="LoRA fine-tune an open base model")
    ap.add_argument("--base", required=True, help="HF model id, e.g. Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--data", required=True, help="JSONL with prompt/response fields")
    ap.add_argument("--out", default="runs/jagx-lora")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    try:
        import torch
        from datasets import Dataset  # type: ignore
        from peft import LoraConfig, get_peft_model  # type: ignore
        from transformers import (  # type: ignore
            AutoModelForCausalLM,
            AutoTokenizer,
            DataCollatorForLanguageModeling,
            Trainer,
            TrainingArguments,
        )
    except ImportError as exc:
        raise SystemExit(
            "Fine-tuning needs the optional extras:\n"
            "    pip install -r requirements-hf.txt\n"
            "    pip install datasets\n"
            f"(missing: {exc.name})"
        ) from exc

    torch.manual_seed(args.seed)
    rows = load_jsonl(args.data)
    if not rows:
        raise SystemExit(f"no rows in {args.data}")

    tok = AutoTokenizer.from_pretrained(args.base)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    def render(row: dict) -> str:
        return f"Question: {row['prompt']}\nAnswer: {row['response']}{tok.eos_token}"

    ds = Dataset.from_list([{"text": render(r)} for r in rows])

    def tokenize(batch):
        return tok(batch["text"], truncation=True, max_length=args.max_len)

    ds = ds.map(tokenize, batched=True, remove_columns=["text"])

    model = AutoModelForCausalLM.from_pretrained(args.base, torch_dtype="auto")
    lora = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    targs = TrainingArguments(
        output_dir=str(out),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        logging_steps=10,
        save_strategy="epoch",
        report_to=[],
        seed=args.seed,
        fp16=torch.cuda.is_available(),
    )
    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=ds,
        data_collator=DataCollatorForLanguageModeling(tok, mlm=False),
    )
    trainer.train()
    model.save_pretrained(out / "adapter")
    tok.save_pretrained(out / "adapter")
    (out / "finetune_config.json").write_text(json.dumps(vars(args), indent=2))
    print(f"[jagx] LoRA adapter saved to {out / 'adapter'}")


if __name__ == "__main__":
    main()
