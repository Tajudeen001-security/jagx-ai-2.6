"""Run offline benchmarks against JagX-owned checkpoints only."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from .evaluate import JagXAdapter, run_eval, summarise


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark a native JagX checkpoint")
    parser.add_argument("--eval-set", default="eval/jagx_eval_v1.json")
    parser.add_argument("--checkpoint", default="runs/jagx-nano-2.6m/checkpoint.pt")
    parser.add_argument("--tokenizer", default="data/processed/tokenizer.json")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-new-tokens", type=int, default=24)
    parser.add_argument("--out-dir", default="eval/results")
    args = parser.parse_args()

    adapter = JagXAdapter(args.checkpoint, args.tokenizer, device=args.device)
    results = run_eval(adapter, args.eval_set, max_new_tokens=args.max_new_tokens)
    print(summarise(results))
    output_dir = Path(args.out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    output_path = output_dir / f"{adapter.name}-{stamp}.json"
    output_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n[jagx] wrote {output_path}")


if __name__ == "__main__":
    main()
