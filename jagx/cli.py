"""Command-line inference.

    python -m jagx.cli "Question: What is 17 + 25?\nAnswer:"
    python -m jagx.cli --interactive
"""

from __future__ import annotations

import argparse
from pathlib import Path

from .runtime import configure_threads

configure_threads()

import torch  # noqa: E402

from .config import ModelConfig  # noqa: E402
from .model import JagXModel
from .tokenizer import BPETokenizer


def load(checkpoint: str, tokenizer: str, device: str = "cpu"):
    ckpt = torch.load(checkpoint, map_location=device)
    cfg = ModelConfig.from_dict(ckpt["model_config"])
    model = JagXModel(cfg)
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    tok = BPETokenizer.load(tokenizer)
    return model, tok


def main() -> None:
    ap = argparse.ArgumentParser(description="JagX AI 2.6 CLI")
    ap.add_argument("prompt", nargs="?", default=None)
    ap.add_argument("--checkpoint", default="runs/jagx-nano-2.6m/checkpoint.pt")
    ap.add_argument("--tokenizer", default="data/processed/tokenizer.json")
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--interactive", action="store_true")
    args = ap.parse_args()

    if not Path(args.checkpoint).exists():
        raise SystemExit(f"checkpoint not found: {args.checkpoint}\nRun `make pipeline` first.")

    model, tok = load(args.checkpoint, args.tokenizer)

    def respond(prompt: str) -> str:
        from .evaluate import format_prompt

        ids = tok.encode(format_prompt(prompt), add_bos=True)
        idx = torch.tensor([ids], dtype=torch.long)
        out = model.generate(
            idx, max_new_tokens=args.max_new_tokens,
            temperature=args.temperature, eos_id=tok.eos_id,
            min_new_tokens=2,
        )
        answer = tok.decode(out[0, len(ids):].tolist()).strip()
        return answer or "[JagX] The model produced no readable text. This checkpoint needs better training data and further training."

    if args.interactive:
        print("JagX AI 2.6 — type a prompt, Ctrl-D to exit.")
        while True:
            try:
                p = input("\n> ")
            except EOFError:
                break
            print(respond(p))
        return

    if not args.prompt:
        raise SystemExit("provide a prompt or use --interactive")
    print(respond(args.prompt))


if __name__ == "__main__":
    main()
