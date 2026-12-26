"""Evaluate Ratchet-LM checkpoints and a transformer on one shared holdout.

The checkpoints use the ARC deterministic record split and the same packed
validation stream.  Repeat ``--ratchet-checkpoint`` to compare independent
Ratchet runs (for example, AdamW versus Muon) without changing the data stream.
This is intentionally a small, standalone utility rather than a modification
of the BTLM overlap-auditing comparison script.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from arc_lm.data import ByteTokenizer, JsonlIndex, PackedBatchStream
from arc_lm.train import resolve_dataset

from .ratchet import load_model_checkpoint as load_ratchet_checkpoint
from .transformer import load_model_checkpoint as load_transformer_checkpoint
from .transformer_train import split_indices


@torch.no_grad()
def evaluate_logits(model, batches: list[torch.Tensor], device) -> dict:
    model.eval()
    total_nll = 0.0
    total_tokens = 0
    batch_nll = []
    for tokens in batches:
        ids = tokens.to(device)
        logits = model(ids[:, :-1])
        losses = F.cross_entropy(
            logits.reshape(-1, model.cfg.vocab_size),
            ids[:, 1:].reshape(-1), reduction="none",
        )
        batch_nll.append(float(losses.mean().item()))
        total_nll += float(losses.sum().item())
        total_tokens += int(losses.numel())
    if not batch_nll or not total_tokens:
        raise ValueError("at least one non-empty evaluation batch is required")
    nll = total_nll / total_tokens
    return {
        "nll": nll,
        "bits_per_byte": nll / math.log(2),
        "perplexity": math.exp(min(nll, 80)),
        "target_tokens": total_tokens,
        "batches": len(batch_nll),
        "batch_nll": batch_nll,
    }


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")
    temporary.replace(path)


def evaluate(args: argparse.Namespace) -> dict:
    if args.eval_batches < 1 or args.eval_batch_size < 1 or args.seq_len < 2:
        raise ValueError("evaluation batches/batch size must be positive and seq_len >= 2")
    data_path, dataset_id, revision = resolve_dataset(args.data)
    index = JsonlIndex.build(data_path, cache_dir=args.cache_dir)
    try:
        _, eval_indices = split_indices(index.records, args.seed, args.eval_records)
        stream = PackedBatchStream(
            index, ByteTokenizer(), batch_size=args.eval_batch_size,
            seq_len=args.seq_len, seed=args.seed + 1_000_003,
            shuffle=True, indices=eval_indices,
        )
        batches = [
            torch.from_numpy(stream.next_batch()).long()
            for _ in range(args.eval_batches)
        ]
        result = {
            "dataset": {
                "id": dataset_id, "revision": revision, "path": str(data_path),
                "records": index.records,
            },
            "validation": {
                "split": "arc-deterministic-record-split",
                "eval_records": int(eval_indices.size),
                "batches": args.eval_batches,
                "batch_size": args.eval_batch_size,
                "seq_len": args.seq_len,
                "seed": args.seed,
                "target_tokens": args.eval_batches * args.eval_batch_size * (args.seq_len - 1),
            },
            "models": {},
        }
        ratchet_paths = args.ratchet_checkpoint
        if isinstance(ratchet_paths, (str, Path)):
            ratchet_paths = [ratchet_paths]
        entries = []
        used_names = set()
        for checkpoint_index, path in enumerate(ratchet_paths):
            # Keep the original single-checkpoint schema, while allowing a
            # repeated flag to compare independent Ratchet optimizer runs.
            name = "ratchet" if len(ratchet_paths) == 1 else Path(path).parent.name
            if name in used_names:
                name = f"{name}_{checkpoint_index + 1}"
            used_names.add(name)
            entries.append((name, path, load_ratchet_checkpoint))
        if args.transformer_checkpoint is not None:
            transformer_name = "transformer"
            suffix = 1
            while transformer_name in used_names:
                transformer_name = f"transformer_{suffix}"
                suffix += 1
            entries.append((
                transformer_name, args.transformer_checkpoint, load_transformer_checkpoint
            ))
        for name, path, loader in entries:
            model, payload = loader(path, args.device)
            result["models"][name] = {
                "checkpoint": str(path),
                "step": int(payload.get("step", -1)),
                "optimizer": payload.get(
                    "optimizer_name",
                    payload.get("training_args", {}).get("optimizer", "adamw"),
                ),
                "parameters": model.parameter_count(),
                "all_parameters_finite": all(
                    bool(torch.isfinite(parameter).all()) for parameter in model.parameters()
                ),
                "metrics": evaluate_logits(model, batches, args.device),
            }
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        if args.output:
            _write_json(Path(args.output), result)
        return result
    finally:
        index.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ratchet-checkpoint", required=True, action="append",
        help="Ratchet checkpoint; repeat to compare multiple runs on one stream",
    )
    parser.add_argument("--transformer-checkpoint")
    parser.add_argument("--data")
    parser.add_argument("--cache-dir", default="data/.arc_cache")
    parser.add_argument("--eval-records", type=int, default=256)
    parser.add_argument("--eval-batches", type=int, default=256)
    parser.add_argument("--eval-batch-size", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output")
    return parser


def main(argv: list[str] | None = None) -> int:
    evaluate(build_parser().parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
