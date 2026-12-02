"""Run the benchmark.

    python -m jagx.benchmark --adapter jagx
    python -m jagx.benchmark --adapter hf --model-id Qwen/Qwen2.5-0.5B-Instruct
    python -m jagx.benchmark --adapter openai --base-url https://api.openai.com/v1 \
        --model gpt-4o-mini --api-key $OPENAI_API_KEY

Writes eval/results/<adapter>-<timestamp>.json and prints a summary.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from .evaluate import (
    HFAdapter,
    JagXAdapter,
    OpenAICompatAdapter,
    run_eval,
    summarise,
)


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark JagX AI 2.6 against baselines")
    ap.add_argument("--adapter", choices=["jagx", "hf", "openai"], default="jagx")
    ap.add_argument("--eval-set", default="eval/jagx_eval_v1.json")
    ap.add_argument("--checkpoint", default="runs/jagx-nano-2.6m/checkpoint.pt")
    ap.add_argument("--tokenizer", default="data/processed/tokenizer.json")
    ap.add_argument("--model-id", default=None, help="HF model id for --adapter hf")
    ap.add_argument("--base-url", default=None, help="OpenAI-compatible base URL")
    ap.add_argument("--model", default=None, help="model name for --adapter openai")
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--max-new-tokens", type=int, default=24)
    ap.add_argument("--out-dir", default="eval/results")
    args = ap.parse_args()

    if args.adapter == "jagx":
        adapter = JagXAdapter(args.checkpoint, args.tokenizer)
    elif args.adapter == "hf":
        if not args.model_id:
            raise SystemExit("--adapter hf needs --model-id")
        adapter = HFAdapter(args.model_id)
    else:
        key = args.api_key or os.environ.get("OPENAI_API_KEY")
        if not (args.base_url and args.model and key):
            raise SystemExit("--adapter openai needs --base-url, --model and an API key")
        adapter = OpenAICompatAdapter(args.base_url, args.model, key)

    results = run_eval(adapter, args.eval_set, max_new_tokens=args.max_new_tokens)
    print(summarise(results))

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    safe = adapter.name.replace("/", "_").replace(":", "_")
    path = out / f"{safe}-{stamp}.json"
    path.write_text(json.dumps(results, indent=2))
    print(f"\n[jagx] wrote {path}")


if __name__ == "__main__":
    main()
