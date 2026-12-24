"""Resumable TinyBrain pretraining for :mod:`weird_lms.btlm`.

Example (from the repository root)::

    PYTHONPATH=src python -m weird_lms.btlm_train \
      --steps 1000 --batch-size 4 --seq-len 256 \
      --output-dir runs/btlm/tinybrain --device cuda

The dataset is read from the local Hugging Face cache by default.  No network
access is needed.  Checkpoints contain both model state and the NumPy data-stream
RNG state, so ``--steps`` is a total target step when resuming.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from .btlm import BTLM, BTLMConfig
from .data import TinyBrainData


def _append_jsonl(path: Path, row: dict) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, sort_keys=True) + "\n")
        f.flush()


def _write_json(path: Path, value: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(value, f, indent=2, sort_keys=True)
        f.write("\n")
    tmp.replace(path)


@torch.no_grad()
def evaluate(model: BTLM, batches: list[np.ndarray], device: str) -> dict:
    """Evaluate fixed batches using target-masked byte NLL."""
    total_nll = 0.0
    total_tokens = 0
    for array in batches:
        ids = torch.from_numpy(array).to(device)
        mask = torch.ones_like(ids)
        mask[:, 0] = 0
        lp = model.score(ids)
        total_nll += float(-(lp * mask).sum().item())
        total_tokens += int(mask.sum().item())
    nll = total_nll / max(total_tokens, 1)
    return {
        "nll": nll,
        "bits_per_byte": nll / math.log(2),
        "perplexity": math.exp(min(nll, 80)),
        "target_tokens": total_tokens,
        "batches": len(batches),
    }


def _generation(model: BTLM, prompt: str, n_new: int, temperature: float, top_k: int, device: str) -> dict:
    if n_new <= 0:
        return {}
    ids = torch.tensor(list(prompt.encode("utf-8")), dtype=torch.long, device=device)
    if ids.numel() == 0:
        ids = torch.tensor([32], dtype=torch.long, device=device)
    generated = model.generate(
        ids[None, :], max_new_tokens=n_new, temperature=temperature,
        top_k=top_k, eos_id=256,
    )[0].tolist()
    # EOS is a boundary marker, not a UTF-8 byte.
    raw = bytes(int(x) for x in generated if int(x) < 256)
    return {
        "prompt": prompt,
        "text": raw.decode("utf-8", "replace"),
        "ids": generated,
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default=None, help="TinyBrain JSONL file or directory")
    p.add_argument("--cache-dir", default="data/.btlm_cache")
    p.add_argument("--output-dir", default="runs/btlm/tinybrain")
    p.add_argument("--resume", default=None, help="latest.pt checkpoint to resume")
    p.add_argument("--rebuild-index", action="store_true")
    p.add_argument("--max-records", type=int, default=None, help="index only a prefix (smoke tests)")

    p.add_argument("--steps", type=int, default=1000, help="total target training step")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--seq-len", type=int, default=256)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--eval-records", type=int, default=256)
    p.add_argument("--eval-batches", type=int, default=4)
    p.add_argument("--eval-batch-size", type=int, default=2)
    p.add_argument("--eval-every", type=int, default=10)
    p.add_argument("--checkpoint-every", type=int, default=10)
    p.add_argument("--log-every", type=int, default=1)

    p.add_argument("--trees-per-update", type=int, default=2)
    p.add_argument("--n-trees", type=int, default=None, help="override trees for each update")
    p.add_argument("--max-depth", type=int, default=4)
    p.add_argument("--eta", type=float, default=0.003)
    p.add_argument("--ngram-bits", type=int, default=18)
    p.add_argument("--base-candidates", type=int, default=384)
    p.add_argument("--chunk-tokens", type=int, default=2048)
    p.add_argument("--max-pair-len", type=int, default=1024)
    p.add_argument("--min-child-samples", type=int, default=32)
    p.add_argument("--gamma", type=float, default=0.5)
    p.add_argument("--l2", type=float, default=4.0)
    p.add_argument("--max-leaf-value", type=float, default=0.2)

    p.add_argument("--generate-prompt", default="The mechanism is")
    p.add_argument("--generate-tokens", type=int, default=0)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-k", type=int, default=50)
    return p


def _check_positive(args: argparse.Namespace) -> None:
    if args.steps < 0:
        raise ValueError("--steps cannot be negative")
    for name in ("batch_size", "seq_len", "eval_batches", "eval_batch_size"):
        if getattr(args, name) < 1:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    for name in ("eval_every", "checkpoint_every", "log_every"):
        if getattr(args, name) < 1:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    _check_positive(args)
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable; use --device cpu")
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    metrics_path = output / "metrics.jsonl"

    data = TinyBrainData(
        args.data,
        args.cache_dir,
        max_records=args.max_records,
        rebuild_index=args.rebuild_index,
        seed=args.seed,
        eval_records=args.eval_records,
    )
    try:
        eval_arrays = data.fixed_eval_batches(
            args.eval_batches, args.eval_batch_size, args.seq_len, seed=args.seed
        )
        extra = {}
        if args.resume:
            model, extra = BTLM.load_with_extra(args.resume, device=args.device)
            start_step = int(extra.get("step", 0))
            if start_step > args.steps:
                raise ValueError("--steps is below the checkpoint's completed step")
            # The data split and sequence shape must match for a meaningful
            # resume.  The source path/records check catches accidental cache
            # reuse without preventing batch-size changes.
            old_sig = extra.get("data_signature", {})
            if old_sig.get("path") and old_sig["path"] != str(data.path):
                raise ValueError("resume dataset path differs from --data")
            if old_sig.get("records") and old_sig["records"] != data.records:
                raise ValueError("resume dataset record count differs")
            if old_sig.get("seq_len", args.seq_len) != args.seq_len:
                raise ValueError("resume seq_len differs from checkpoint")
            rng = np.random.default_rng(args.seed + 17)
            if extra.get("train_rng_state") is not None:
                rng.bit_generator.state = extra["train_rng_state"]
            tokens_trained = int(extra.get("tokens_trained", 0))
        else:
            token_bytes = [bytes([i]) for i in range(256)] + [b""]
            cfg = BTLMConfig(
                vocab_size=257,
                device=args.device,
                seed=args.seed,
                trees_per_update=args.trees_per_update,
                max_depth=args.max_depth,
                eta=args.eta,
                ngram_bits=args.ngram_bits,
                base_candidates=args.base_candidates,
                chunk_tokens=args.chunk_tokens,
                max_pair_len=args.max_pair_len,
                min_child_samples=args.min_child_samples,
                gamma=args.gamma,
                l2=args.l2,
                max_leaf_value=args.max_leaf_value,
            )
            model = BTLM(cfg, token_bytes=token_bytes)
            start_step = 0
            tokens_trained = 0
            rng = np.random.default_rng(args.seed + 17)

        data_signature = {
            "id": "exnivo/tinybrain-base",
            "path": str(data.path),
            "records": data.records,
            "index": data.index_metadata,
            "split": data.split,
            "seq_len": args.seq_len,
            "seed": args.seed,
        }
        config_row = {
            "args": vars(args),
            "model": asdict(model.cfg),
            "data": data_signature,
        }
        _write_json(output / "config.json", config_row)

        def save_checkpoint(path: Path, step: int, last_eval: dict) -> None:
            extra_row = {
                "step": step,
                "tokens_trained": tokens_trained,
                "train_rng_state": rng.bit_generator.state,
                "data_signature": data_signature,
                "args": vars(args),
                "last_eval": last_eval,
            }
            tmp = path.with_suffix(path.suffix + ".tmp")
            model.save(str(tmp), extra=extra_row)
            tmp.replace(path)

        last_eval = evaluate(model, eval_arrays, args.device)
        if start_step == 0:
            _append_jsonl(metrics_path, {"step": 0, "split": "eval", **last_eval})
            print(f"step 0 eval nll={last_eval['nll']:.6f} bits/byte={last_eval['bits_per_byte']:.6f}", flush=True)
        else:
            print(f"resumed at step {start_step}; eval nll={last_eval['nll']:.6f}", flush=True)

        segment_start = time.time()
        for step in range(start_step + 1, args.steps + 1):
            array = data.training_batch(args.batch_size, args.seq_len, rng)
            ids = torch.from_numpy(array).to(args.device)
            mask = torch.ones_like(ids)
            mask[:, 0] = 0
            stats = model.update(
                ids, mask, n_trees=args.n_trees, report=True
            )
            tokens_trained += int(mask.sum().item())
            if step == 1 or step % args.log_every == 0 or step == args.steps:
                row = {
                    "step": step,
                    "split": "train",
                    "loss_before": stats.get("loss_before"),
                    "loss_after": stats.get("loss_after"),
                    "n_tokens": int(mask.sum().item()),
                    "trees": int(stats.get("n_trees", len(model.trees))),
                    "tokens_trained": tokens_trained,
                }
                _append_jsonl(metrics_path, row)
                print(
                    f"step {step} train {stats.get('loss_before', float('nan')):.4f}"
                    f"->{stats.get('loss_after', float('nan')):.4f} "
                    f"trees={len(model.trees)} tokens={tokens_trained}",
                    flush=True,
                )
            if step % args.eval_every == 0 or step == args.steps:
                last_eval = evaluate(model, eval_arrays, args.device)
                _append_jsonl(metrics_path, {"step": step, "split": "eval", **last_eval})
                print(
                    f"step {step} eval nll={last_eval['nll']:.6f} "
                    f"bits/byte={last_eval['bits_per_byte']:.6f}",
                    flush=True,
                )
            if step % args.checkpoint_every == 0 or step == args.steps:
                save_checkpoint(output / "latest.pt", step, last_eval)

        # Also support --steps 0 and a resume that is already complete.
        if args.steps == 0 or start_step >= args.steps:
            save_checkpoint(output / "latest.pt", start_step, last_eval)
        save_checkpoint(output / "final.pt", args.steps, last_eval)
        generation = _generation(
            model, args.generate_prompt, args.generate_tokens,
            args.temperature, args.top_k, args.device,
        )
        if generation:
            (output / "generation.txt").write_text(generation["text"], encoding="utf-8")
        summary = {
            "status": "complete",
            "dataset": data_signature,
            "model": asdict(model.cfg),
            "training": {
                "steps_completed": args.steps,
                "tokens_trained": tokens_trained,
                "elapsed_sec": time.time() - segment_start,
                "final_eval": last_eval,
                "trees": len(model.trees),
                "updates": model.n_updates,
            },
            "args": vars(args),
            "feature_importance": model.feature_importance(10),
            "generation": generation,
        }
        _write_json(output / "summary.json", summary)
        print(f"saved {output / 'final.pt'}; final eval {last_eval}", flush=True)
        return 0
    finally:
        data.close()


if __name__ == "__main__":
    raise SystemExit(main())
