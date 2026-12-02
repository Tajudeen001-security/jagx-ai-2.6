"""Prepare the training data.

    python -m jagx.prepare --source synthetic --out data/processed
    python -m jagx.prepare --source file --input a.txt b.txt --out data/processed
    python -m jagx.prepare --source hf --hf-name wikitext --out data/processed
"""

from __future__ import annotations

import argparse
import json

from .data import file_corpus, hf_corpus, prepare, synthetic_corpus


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare JagX AI 2.6 training data")
    ap.add_argument("--source", choices=["synthetic", "file", "hf"], default="synthetic")
    ap.add_argument("--input", nargs="*", default=None, help="text files for --source file")
    ap.add_argument("--hf-name", default="wikitext", help="HF dataset name for --source hf")
    ap.add_argument("--hf-limit", type=int, default=50000)
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--vocab-size", type=int, default=4096)
    ap.add_argument("--n-examples", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    if args.source == "synthetic":
        docs = synthetic_corpus(args.n_examples, seed=args.seed)
    elif args.source == "file":
        if not args.input:
            raise SystemExit("--source file needs --input <paths>")
        docs = file_corpus(args.input)
    else:
        docs = hf_corpus(args.hf_name, limit=args.hf_limit)

    print(f"[jagx] {len(docs)} documents from source={args.source}")
    result = prepare(
        docs, args.out, vocab_size=args.vocab_size, seed=args.seed
    )
    print(json.dumps({
        "out_dir": str(result.out_dir),
        "vocab_size": result.vocab_size,
        "train_tokens": result.train_tokens,
        "val_tokens": result.val_tokens,
    }, indent=2))


if __name__ == "__main__":
    main()
