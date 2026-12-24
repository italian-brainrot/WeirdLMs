"""Evaluate a BTLM checkpoint on fixed TinyBrain validation batches.

Example::

    PYTHONPATH=src python -m weird_lms.btlm_eval \
      runs/btlm/tinybrain/final.pt --eval-batches 64 --device cuda

The output JSON contains full-model and optional count-base-only metrics.  A
short generation sample is written beside the JSON when requested.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

import torch

from .btlm import BTLM
from .btlm_train import _generation, evaluate
from .data import TinyBrainData


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint")
    p.add_argument("--data", default=None)
    p.add_argument("--cache-dir", default="data/.btlm_cache")
    p.add_argument("--output", default=None)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--eval-records", type=int, default=256)
    p.add_argument("--eval-batches", type=int, default=64)
    p.add_argument("--eval-batch-size", type=int, default=2)
    p.add_argument("--seq-len", type=int, default=256)
    p.add_argument("--base-only", action="store_true")
    p.add_argument("--generate-prompt", default="The mechanism is")
    p.add_argument("--generate-tokens", type=int, default=32)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-k", type=int, default=50)
    args = p.parse_args(argv)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")

    model, extra = BTLM.load_with_extra(args.checkpoint, device=args.device)
    data = TinyBrainData(
        args.data, args.cache_dir, seed=args.seed,
        eval_records=args.eval_records,
    )
    try:
        batches = data.fixed_eval_batches(
            args.eval_batches, args.eval_batch_size, args.seq_len, seed=args.seed
        )
        full = evaluate(model, batches, args.device)
        row = {
            "checkpoint": args.checkpoint,
            "step": extra.get("step"),
            "eval_batches": args.eval_batches,
            "eval_batch_size": args.eval_batch_size,
            "seq_len": args.seq_len,
            "full": full,
        }
        if args.base_only:
            trees, groups, stacks = model.trees, model._groups, model._stacks
            model.trees, model._groups, model._stacks = [], {}, {}
            try:
                row["base_only"] = evaluate(model, batches, args.device)
            finally:
                model.trees, model._groups, model._stacks = trees, groups, stacks
        generation = _generation(
            model, args.generate_prompt, args.generate_tokens,
            args.temperature, args.top_k, args.device,
        )
        if generation:
            row["generation"] = generation
        output = Path(args.output or (Path(args.checkpoint).parent / "evaluation.json"))
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(row, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        if generation:
            (output.parent / "generation.txt").write_text(generation["text"], encoding="utf-8")
        print(json.dumps(row, indent=2, sort_keys=True))
        return 0
    finally:
        data.close()


if __name__ == "__main__":
    raise SystemExit(main())
