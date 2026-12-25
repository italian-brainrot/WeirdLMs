"""Evaluate an ARC-LM checkpoint on a fixed, disjoint TinyBrain split."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .data import ByteTokenizer, JsonlIndex, PackedBatchStream
from .train import _split_indices, load_checkpoint, resolve_dataset


def evaluate_batches(model, batches: Iterable[torch.Tensor]) -> dict[str, float | int]:
    """Return token- and batch-level NLL statistics for fixed batches."""
    batch_losses: list[float] = []
    token_losses: list[float] = []
    for tokens in batches:
        logits = model(tokens)
        losses = F.cross_entropy(
            logits.reshape(-1, model.cfg.vocab_size),
            tokens[:, 1:].reshape(-1),
            reduction="none",
        )
        batch_losses.append(float(losses.detach().mean()))
        token_losses.extend(losses.detach().float().cpu().tolist())
    if not batch_losses:
        raise ValueError("at least one evaluation batch is required")
    batch_array = np.asarray(batch_losses, dtype=np.float64)
    token_array = np.asarray(token_losses, dtype=np.float64)
    ordered_batches = sorted(batch_losses)
    return {
        "eval_batches": len(batch_losses),
        "eval_target_tokens": int(token_array.size),
        "nll_mean": float(token_array.mean()),
        # Preserve the historical ARC-LM metric: the upper middle batch NLL
        # (sorted(losses)[len(losses)//2]). Also expose unambiguous alternatives.
        "nll_median": float(ordered_batches[len(ordered_batches) // 2]),
        "token_nll_median": float(np.median(token_array)),
        "batch_nll_median": float(np.median(batch_array)),
        "batch_nll_median_upper": float(ordered_batches[len(ordered_batches) // 2]),
        "nll_std": float(batch_array.std()),
        "first64_nll": float(batch_array[:64].mean()),
        "last64_nll": float(batch_array[-64:].mean()),
        "min_batch_nll": float(batch_array.min()),
        "max_batch_nll": float(batch_array.max()),
        "nll_min": float(batch_array.min()),
        "nll_max": float(batch_array.max()),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", help="JSONL path or directory; defaults to cached TinyBrain")
    parser.add_argument("--cache-dir", default=".arc_cache")
    parser.add_argument("--output", help="optional JSON output path")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seq-len", type=int)
    parser.add_argument("--eval-records", type=int)
    parser.add_argument("--eval-batches", type=int, default=256)
    parser.add_argument("--eval-batch-size", type=int)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args(argv)
    if args.eval_batches <= 0:
        raise ValueError("eval_batches must be positive")

    model, payload = load_checkpoint(args.checkpoint, args.device)
    saved = payload.get("training_args", {})
    seq_len = args.seq_len if args.seq_len is not None else int(saved.get("seq_len", 256))
    eval_records = (
        args.eval_records if args.eval_records is not None
        else int(saved.get("eval_records", 256))
    )
    seed = args.seed if args.seed is not None else int(saved.get("seed", 1337))
    eval_batch_size = (
        args.eval_batch_size if args.eval_batch_size is not None
        else int(saved.get("eval_batch_size") or 4)
    )
    if seq_len < 2 or eval_records <= 0 or eval_batch_size <= 0:
        raise ValueError("seq_len >= 2 and positive eval_records/eval_batch_size are required")

    data_path, dataset_id, revision = resolve_dataset(args.data)
    index = JsonlIndex.build(data_path, cache_dir=args.cache_dir)
    try:
        _, eval_indices = _split_indices(index.records, seed, eval_records)
        stream = PackedBatchStream(
            index, ByteTokenizer(), batch_size=eval_batch_size, seq_len=seq_len,
            seed=seed + 1_000_003, shuffle=True, indices=eval_indices,
        )
        batches = [
            torch.from_numpy(stream.next_batch()).long().to(args.device)
            for _ in range(args.eval_batches)
        ]
        result = evaluate_batches(model, batches)
    finally:
        index.close()

    optimizer_state = payload.get("optimizer_state")
    optimizer_finite = None
    if optimizer_state is not None:
        moments = list(optimizer_state.get("first_moment", {}).values()) + list(
            optimizer_state.get("second_moment", {}).values()
        )
        optimizer_finite = all(bool(torch.isfinite(x).all()) for x in moments)
    result.update({
        "checkpoint": args.checkpoint,
        "step": int(payload.get("step", -1)),
        "dataset": str(data_path),
        "dataset_id": dataset_id,
        "revision": revision,
        "seq_len": seq_len,
        "eval_records": eval_records,
        "eval_batch_size": eval_batch_size,
        "seed": seed,
        "all_parameters_finite": all(bool(torch.isfinite(p).all()) for p in model.parameters()),
        "optimizer_finite": optimizer_finite,
        "sha256": hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest(),
    })
    text = json.dumps(result, indent=2, sort_keys=True)
    print(text)
    if args.output:
        Path(args.output).write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
