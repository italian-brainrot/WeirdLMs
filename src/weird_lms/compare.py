"""Compare byte-level TinyBrain checkpoints on one held-out evaluation stream.

ARC-LM and the new transformer use the same deterministic record split.  BTLM
used a different random-access data stream, so this script replays its fresh
training batches and fixed training-time validation batches, then removes any
ARC-LM validation records that BTLM actually read.  The remaining records are
held out from all three models.  This is
important: merely comparing the old logged NLLs would use different validation
sets and could leak validation records between runs.

Run from the repository root, for example::

    PYTHONPATH=src ~/Projects/basalt-unload/basalt-gpu \
      python -m weird_lms.compare \
        --transformer-checkpoint runs/transformer/tinybrain/final.pt \
        --arc-checkpoint runs/arc-lm/tinybrain-pretrained/final.pt \
        --btlm-checkpoint runs/btlm/tinybrain/final.pt \
        --output runs/transformer/tinybrain/comparison.json

The BTLM overlap check supports the preserved fresh 1,000-step run.  A resumed
BTLM run needs its original initial RNG state before an automatic overlap
check can be exact; the script refuses to guess in that case.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from arc_lm.data import ByteTokenizer, JsonlIndex, PackedBatchStream
from arc_lm.train import load_checkpoint as load_arc_checkpoint
from arc_lm.train import resolve_dataset

from .btlm import BTLM
from .data import TinyBrainData
from .transformer import load_model_checkpoint
from .transformer_train import split_indices


def _metrics(batch_losses: list[float], token_losses: list[float]) -> dict:
    if not batch_losses or not token_losses:
        raise ValueError("at least one evaluation batch is required")
    batches = np.asarray(batch_losses, dtype=np.float64)
    tokens = np.asarray(token_losses, dtype=np.float64)
    ordered = sorted(batch_losses)
    nll = float(tokens.mean())
    return {
        "eval_batches": len(batch_losses),
        "eval_target_tokens": int(tokens.size),
        "nll_mean": nll,
        "nll": nll,
        "bits_per_byte": nll / math.log(2),
        "perplexity": math.exp(min(nll, 80)),
        "nll_median": float(ordered[len(ordered) // 2]),
        "batch_nll_median_upper": float(ordered[len(ordered) // 2]),
        "token_nll_median": float(np.median(tokens)),
        "nll_std": float(batches.std()),
        "first64_nll": float(batches[:64].mean()),
        "last64_nll": float(batches[-64:].mean()),
        "min_batch_nll": float(batches.min()),
        "max_batch_nll": float(batches.max()),
        "batch_nll": batch_losses,
    }


@torch.no_grad()
def evaluate_arc_or_transformer(model, batches: list[torch.Tensor], device, *, transformer: bool) -> dict:
    """Evaluate models that return next-token logits."""
    model.eval()
    batch_losses = []
    token_losses = []
    for tokens in batches:
        ids = tokens.to(device)
        logits = model(ids[:, :-1]) if transformer else model(ids)
        losses = F.cross_entropy(
            logits.reshape(-1, model.cfg.vocab_size),
            ids[:, 1:].reshape(-1),
            reduction="none",
        )
        batch_losses.append(float(losses.mean().item()))
        token_losses.extend(losses.detach().float().cpu().tolist())
    return _metrics(batch_losses, token_losses)


@torch.no_grad()
def evaluate_btlm(model: BTLM, batches: list[torch.Tensor], device) -> dict:
    """Evaluate BTLM's observed-token log probabilities with the same targets."""
    model.eval()
    batch_losses = []
    token_losses = []
    for tokens in batches:
        ids = tokens.to(device)
        # score() returns log P(x_t | x_<t), not a vocabulary logit matrix.
        losses = -model.score(ids)[:, 1:]
        batch_losses.append(float(losses.mean().item()))
        token_losses.extend(losses.detach().float().cpu().tolist())
    return _metrics(batch_losses, token_losses)


def _btlm_training_records(
    checkpoint: str, data_path: Path, cache_dir: str
) -> tuple[set[int], dict]:
    """Replay fresh BTLM training/evaluation streams and return records read."""
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    extra = payload.get("extra", {})
    args = extra.get("args", {})
    if args.get("resume"):
        raise ValueError(
            "automatic BTLM overlap verification requires a fresh checkpoint; "
            "a resumed run needs its original stream RNG state"
        )
    saved_path = extra.get("data_signature", {}).get("path")
    if saved_path and Path(saved_path).resolve() != data_path.resolve():
        raise ValueError("BTLM checkpoint and comparison dataset paths differ")
    seed = int(args.get("seed", 1337))
    data = TinyBrainData(
        str(data_path),
        args.get("cache_dir") or cache_dir,
        max_records=args.get("max_records"),
        seed=seed,
        eval_records=int(args.get("eval_records", 256)),
    )
    training_used: set[int] = set()
    evaluation_used: set[int] = set()
    reading_evaluation = False
    original = data._record_array

    def recording_record_array(index: int):
        target = evaluation_used if reading_evaluation else training_used
        target.add(int(index))
        return original(index)

    data._record_array = recording_record_array
    try:
        rng = np.random.default_rng(seed + 17)
        steps = int(extra.get("step", args.get("steps", 0)))
        for _ in range(steps):
            data.training_batch(
                int(args.get("batch_size", 4)), int(args.get("seq_len", 256)), rng
            )
        # The BTLM trainer materializes this fixed evaluation stream once at
        # startup and reuses it for model selection throughout training.
        reading_evaluation = True
        data.fixed_eval_batches(
            int(args.get("eval_batches", 4)),
            int(args.get("eval_batch_size", 2)),
            int(args.get("seq_len", 256)),
            seed=seed,
        )
    finally:
        data.close()
    used = training_used | evaluation_used
    return used, {
        "checkpoint": checkpoint,
        "step": int(extra.get("step", args.get("steps", 0))),
        "records_read": len(used),
        "training_records_read": len(training_used),
        "evaluation_records_read": len(evaluation_used),
        "fresh_run_verified": True,
    }


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _finite_parameters(model) -> bool:
    return all(bool(torch.isfinite(parameter).all()) for parameter in model.parameters())


def compare(args: argparse.Namespace) -> dict:
    if args.eval_batches <= 0 or args.eval_batch_size <= 0 or args.seq_len < 2:
        raise ValueError("evaluation batches/batch size must be positive and seq_len >= 2")
    data_path, dataset_id, revision = resolve_dataset(args.data)
    index = JsonlIndex.build(data_path, cache_dir=args.cache_dir)
    try:
        _, arc_eval_indices = split_indices(index.records, args.seed, args.eval_records)
        btlm_used, btlm_replay = _btlm_training_records(
            args.btlm_checkpoint, data_path, args.cache_dir
        )
        arc_eval_set = set(map(int, arc_eval_indices))
        excluded = sorted(arc_eval_set & btlm_used)
        common_indices = np.asarray(
            [int(index) for index in arc_eval_indices if int(index) not in btlm_used],
            dtype=np.int64,
        )
        if common_indices.size < 16:
            raise ValueError("too few records remain for a useful shared evaluation")

        stream = PackedBatchStream(
            index,
            ByteTokenizer(),
            batch_size=args.eval_batch_size,
            seq_len=args.seq_len,
            seed=args.seed + 1_000_003,
            shuffle=True,
            indices=common_indices,
        )
        batches = [
            torch.from_numpy(stream.next_batch()).long()
            for _ in range(args.eval_batches)
        ]
        target_tokens = args.eval_batches * args.eval_batch_size * (args.seq_len - 1)
        result = {
            "dataset": {
                "id": dataset_id,
                "revision": revision,
                "path": str(data_path),
                "records": index.records,
            },
            "validation": {
                "arc_eval_records": int(arc_eval_indices.size),
                "btlm_training_records_read": btlm_replay["training_records_read"],
                "btlm_evaluation_records_read": btlm_replay["evaluation_records_read"],
                "btlm_records_read": btlm_replay["records_read"],
                "excluded_record_ids": excluded,
                "evaluation_records": int(common_indices.size),
                "evaluation_indices_sha256": hashlib.sha256(
                    np.asarray(common_indices, dtype=np.int64).tobytes()
                ).hexdigest(),
                "batches": args.eval_batches,
                "batch_size": args.eval_batch_size,
                "seq_len": args.seq_len,
                "seed": args.seed,
                "target_tokens": target_tokens,
                "description": (
                    "ARC-LM/transformer held-out records minus records read by "
                    "the fresh BTLM training and training-time validation streams"
                ),
            },
            "models": {},
        }

        # Load one model at a time to keep peak GPU memory small.
        arc_model, arc_payload = load_arc_checkpoint(args.arc_checkpoint, args.device)
        result["models"]["arc_lm"] = {
            "checkpoint": args.arc_checkpoint,
            "step": int(arc_payload.get("step", -1)),
            "parameters": sum(p.numel() for p in arc_model.parameters()),
            "all_parameters_finite": _finite_parameters(arc_model),
            "sha256": _sha256(args.arc_checkpoint),
            "metrics": evaluate_arc_or_transformer(
                arc_model, batches, args.device, transformer=False
            ),
        }
        del arc_model
        torch.cuda.empty_cache()

        if args.arc_candidate_checkpoint:
            candidate_model, candidate_payload = load_arc_checkpoint(
                args.arc_candidate_checkpoint, args.device
            )
            result["models"]["arc_lm_update_ft"] = {
                "checkpoint": args.arc_candidate_checkpoint,
                "step": int(candidate_payload.get("step", -1)),
                "parameters": sum(p.numel() for p in candidate_model.parameters()),
                "all_parameters_finite": _finite_parameters(candidate_model),
                "sha256": _sha256(args.arc_candidate_checkpoint),
                "metrics": evaluate_arc_or_transformer(
                    candidate_model, batches, args.device, transformer=False
                ),
            }
            del candidate_model
            torch.cuda.empty_cache()

        transformer_model, transformer_payload = load_model_checkpoint(
            args.transformer_checkpoint, args.device
        )
        result["models"]["transformer"] = {
            "checkpoint": args.transformer_checkpoint,
            "step": int(transformer_payload.get("step", -1)),
            "parameters": transformer_model.parameter_count(),
            "all_parameters_finite": _finite_parameters(transformer_model),
            "sha256": _sha256(args.transformer_checkpoint),
            "metrics": evaluate_arc_or_transformer(
                transformer_model, batches, args.device, transformer=True
            ),
        }
        del transformer_model
        torch.cuda.empty_cache()

        btlm_model, btlm_extra = BTLM.load_with_extra(args.btlm_checkpoint, device=args.device)
        result["models"]["btlm"] = {
            "checkpoint": args.btlm_checkpoint,
            "step": int(btlm_extra.get("step", -1)),
            "trees": len(btlm_model.trees),
            "all_parameters_finite": _finite_parameters(btlm_model),
            "sha256": _sha256(args.btlm_checkpoint),
            "metrics": evaluate_btlm(btlm_model, batches, args.device),
        }
        del btlm_model
        torch.cuda.empty_cache()
        result["btlm_replay"] = btlm_replay
        return result
    finally:
        index.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", help="TinyBrain JSONL path or directory")
    parser.add_argument("--cache-dir", default="data/.arc_cache")
    parser.add_argument("--transformer-checkpoint", default="runs/transformer/tinybrain/final.pt")
    parser.add_argument("--arc-checkpoint", default="runs/arc-lm/tinybrain-pretrained/final.pt")
    parser.add_argument(
        "--arc-candidate-checkpoint", default=None,
        help="optional ARC-LM fine-tune checkpoint to include in the same evaluation",
    )
    parser.add_argument("--btlm-checkpoint", default="runs/btlm/tinybrain/final.pt")
    parser.add_argument("--output", default="runs/transformer/tinybrain/comparison.json")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--eval-records", type=int, default=256)
    parser.add_argument("--eval-batches", type=int, default=256)
    parser.add_argument("--eval-batch-size", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=256)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    result = compare(args)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    for name, row in result["models"].items():
        metrics = row["metrics"]
        print(
            f"{name}: NLL={metrics['nll_mean']:.6f} "
            f"bits/byte={metrics['bits_per_byte']:.6f} "
            f"targets={metrics['eval_target_tokens']}"
        )
    print(f"excluded BTLM-overlap records: {result['validation']['excluded_record_ids']}")
    print(f"wrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
