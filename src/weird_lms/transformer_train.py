"""Train the conventional transformer baseline on TinyBrain.

The data stream and record split intentionally come from :mod:`arc_lm.train` /
:mod:`arc_lm.data`.  This makes a fresh transformer run consume the same
training records and fixed validation batches as the canonical ARC-LM run,
rather than comparing models on unrelated samples.

Example::

    PYTHONPATH=src python -m weird_lms.transformer_train \
      --output-dir runs/transformer/tinybrain --steps 50000 \
      --batch-size 8 --seq-len 256 --device cuda

``--steps`` is the total target step when resuming.  Checkpoints contain the
model, optimizer state, packed-stream state, and Torch RNG states.  The default
is AdamW; ``--optimizer muon`` enables hybrid Muon/AdamW optimization.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from arc_lm.data import ByteTokenizer, JsonlIndex, PackedBatchStream
from arc_lm.train import resolve_dataset

from .transformer import (
    TransformerConfig,
    TransformerLM,
    save_model_checkpoint,
)


RATCHET_CONFIG_FIELDS = (
    "d_head", "d_value", "chunk_size", "n_banks", "bank_rho_min",
    "lam", "jitter", "attn_every", "tie_embeddings", "use_uncertainty_gate",
    "bocpd_regimes", "bocpd_chunk_size", "bocpd_hazard", "bocpd_noise_var",
    "bocpd_detach_weights", "bohning_output", "bohning_prior_precision",
    "bohning_curvature", "bohning_decay", "bohning_chunk_size", "bohning_passes",
    "bohning_detach_chunks", "bohning_carry_state", "bohning_update_chunk_size",
    "rope_theta", "resid_scale",
)


def _model_api(model_kind: str):
    """Return the config, model, and checkpoint writer for an architecture."""
    if model_kind == "transformer":
        return TransformerConfig, TransformerLM, save_model_checkpoint
    if model_kind == "ratchet":
        from .ratchet import (
            RatchetConfig,
            RatchetLM,
            save_model_checkpoint as save_ratchet_checkpoint,
        )
        return RatchetConfig, RatchetLM, save_ratchet_checkpoint
    raise ValueError(f"unknown model kind: {model_kind}")


def _new_config(args: argparse.Namespace, tokenizer, config_cls, model_kind: str):
    kwargs = {
        "vocab_size": tokenizer.vocab_size,
        "d_model": args.d_model if args.d_model is not None else 192,
        "n_layers": args.n_layers if args.n_layers is not None else 4,
        "n_heads": args.n_heads if args.n_heads is not None else 4,
        "d_ff": args.d_ff if args.d_ff is not None else 768,
        "max_seq_len": args.seq_len,
        "dropout": args.dropout if args.dropout is not None else 0.0,
    }
    if model_kind == "ratchet":
        for name in RATCHET_CONFIG_FIELDS:
            value = getattr(args, name, None)
            if value is not None:
                if name == "bank_rho_min":
                    value = tuple(value)
                kwargs[name] = value
    return config_cls(**kwargs)


def _append_jsonl(path: Path, row: dict) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, sort_keys=True) + "\n")
        handle.flush()


def _write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, default=str)
        handle.write("\n")
    temporary.replace(path)


def _cpu(value):
    if torch.is_tensor(value):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: _cpu(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_cpu(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_cpu(item) for item in value)
    return value


def split_indices(
    records: int, seed: int, requested_eval_records: int
) -> tuple[np.ndarray, np.ndarray]:
    """The exact deterministic record split used by ``arc_lm.train``."""
    if records < 2:
        raise ValueError("at least two records are needed for train/validation splits")
    if requested_eval_records <= 0:
        raise ValueError("eval_records must be positive")
    eval_count = min(requested_eval_records, max(1, records // 10), records - 1)
    rng = np.random.default_rng(np.random.SeedSequence([seed, 0xA2C]))
    permutation = rng.permutation(records)
    return permutation[eval_count:].copy(), permutation[:eval_count].copy()


def learning_rate(
    step: int,
    args: argparse.Namespace,
    *,
    base_lr: float | None = None,
    min_lr: float | None = None,
) -> float:
    """Linear warmup followed by cosine decay; ``step`` is zero-based.

    The optional endpoints let the hybrid Muon optimizer use a different
    schedule for matrix weights while retaining the original AdamW schedule.
    """
    lr = args.lr if base_lr is None else base_lr
    minimum = args.min_lr if min_lr is None else min_lr
    if step < args.warmup_steps:
        return lr * (step + 1) / max(args.warmup_steps, 1)
    denominator = max(args.steps - args.warmup_steps - 1, 1)
    progress = min(max((step - args.warmup_steps) / denominator, 0.0), 1.0)
    return minimum + 0.5 * (lr - minimum) * (1.0 + math.cos(math.pi * progress))


@torch.no_grad()
def evaluate(
    model: TransformerLM, batches: list[torch.Tensor], device: torch.device | str,
    *, return_batches: bool = False,
) -> dict:
    """Evaluate next-token NLL on fixed ``(batch, time)`` token tensors."""
    was_training = model.training
    model.eval()
    total_nll = 0.0
    total_tokens = 0
    batch_losses = []
    for tokens in batches:
        ids = tokens.to(device)
        logits = model(ids[:, :-1])
        losses = F.cross_entropy(
            logits.reshape(-1, model.cfg.vocab_size),
            ids[:, 1:].reshape(-1),
            reduction="none",
        )
        batch_losses.append(float(losses.mean().item()))
        total_nll += float(losses.sum().item())
        total_tokens += int(losses.numel())
    if was_training:
        model.train()
    if not batch_losses or total_tokens == 0:
        raise ValueError("at least one non-empty evaluation batch is required")
    nll = total_nll / total_tokens
    result = {
        "nll": nll,
        "bits_per_byte": nll / math.log(2),
        "perplexity": math.exp(min(nll, 80)),
        "target_tokens": total_tokens,
        "batches": len(batch_losses),
    }
    if return_batches:
        result["batch_nll"] = batch_losses
    return result


@torch.no_grad()
def generate(
    model: TransformerLM,
    tokenizer: ByteTokenizer,
    prompt: str,
    n_new: int,
    device: torch.device | str,
    *,
    temperature: float = 0.7,
    top_k: int = 50,
) -> dict:
    if n_new <= 0:
        return {}
    if not prompt:
        raise ValueError("generation prompt must not be empty")
    if temperature <= 0 or top_k <= 0:
        raise ValueError("temperature and top_k must be positive")
    prompt_ids = tokenizer.encode(prompt, add_eos=False)
    ids = torch.from_numpy(prompt_ids).long().unsqueeze(0).to(device)
    generated: list[int] = []
    was_training = model.training
    model.eval()
    for _ in range(n_new):
        context = ids[:, -model.cfg.max_seq_len:]
        logits = model(context)[0, -1].float() / temperature
        if top_k < model.cfg.vocab_size:
            threshold = torch.topk(logits, top_k).values[-1]
            logits = logits.masked_fill(logits < threshold, -float("inf"))
        if top_k == 1:
            next_id = int(logits.argmax().item())
        else:
            next_id = int(torch.multinomial(torch.softmax(logits, dim=-1), 1).item())
        if next_id == tokenizer.eos_token_id:
            break
        generated.append(next_id)
        ids = torch.cat((ids, torch.tensor([[next_id]], device=device)), dim=1)
    if was_training:
        model.train()
    # Keep the display sample free of trailing whitespace; IDs retain the exact
    # generated bytes, including any spaces.
    text = tokenizer.decode(generated).rstrip()
    return {"prompt": prompt, "text": text, "ids": generated}


def _data_signature(index: JsonlIndex, args: argparse.Namespace) -> dict:
    return {
        "source_path": str(index.path),
        "size_bytes": int(index.metadata.get("size_bytes", index.path.stat().st_size)),
        "mtime_ns": int(index.metadata.get("mtime_ns", index.path.stat().st_mtime_ns)),
        "tokenizer": "utf8-byte-v1",
        "batch_size": int(args.batch_size),
        "seq_len": int(args.seq_len),
        "seed": int(args.seed),
        "shuffle": bool(args.shuffle),
        "max_records": args.max_records,
        "eval_records": int(args.eval_records),
    }


def _validate_args(args: argparse.Namespace) -> None:
    if args.steps < 0:
        raise ValueError("steps must be non-negative")
    for name in ("batch_size", "seq_len", "eval_batches", "eval_batch_size"):
        if getattr(args, name) < 1:
            raise ValueError(f"{name} must be positive")
    if args.seq_len < 2:
        raise ValueError("seq_len must be at least 2")
    for name in ("eval_every", "checkpoint_every", "log_every"):
        if getattr(args, name) < 1:
            raise ValueError(f"{name} must be positive")
    if args.eval_records <= 0:
        raise ValueError("eval_records must be positive")
    if args.lr <= 0 or args.min_lr < 0 or args.min_lr > args.lr:
        raise ValueError("require 0 <= min_lr <= lr and lr > 0")
    if args.warmup_steps < 0 or args.weight_decay < 0 or args.grad_clip <= 0:
        raise ValueError("invalid warmup, weight decay, or gradient clipping setting")
    optimizer_name = getattr(args, "optimizer", "adamw")
    if optimizer_name not in ("adamw", "muon"):
        raise ValueError("optimizer must be 'adamw' or 'muon'")
    if optimizer_name == "muon":
        muon_lr = getattr(args, "muon_lr", 0.02)
        muon_min_lr = getattr(args, "muon_min_lr", 0.002)
        muon_weight_decay = getattr(args, "muon_weight_decay", None)
        if muon_lr <= 0 or muon_min_lr < 0 or muon_min_lr > muon_lr:
            raise ValueError("require 0 <= muon_min_lr <= muon_lr and muon_lr > 0")
        if not 0.0 <= getattr(args, "muon_momentum", 0.95) < 1.0:
            raise ValueError("muon_momentum must be in [0, 1)")
        if getattr(args, "muon_ns_steps", 5) < 1:
            raise ValueError("muon_ns_steps must be positive")
        if muon_weight_decay is not None and muon_weight_decay < 0:
            raise ValueError("muon_weight_decay must be non-negative")


def _build_optimizer(model: torch.nn.Module, args: argparse.Namespace):
    """Construct the selected optimizer without changing the AdamW default."""
    optimizer_name = getattr(args, "optimizer", "adamw")
    if optimizer_name == "adamw":
        return torch.optim.AdamW(
            model.parameters(),
            lr=args.lr,
            betas=(args.beta1, args.beta2),
            eps=args.adam_eps,
            weight_decay=args.weight_decay,
        )
    if optimizer_name == "muon":
        from .muon import make_muon_optimizer

        return make_muon_optimizer(
            model,
            muon_lr=args.muon_lr,
            adam_lr=args.lr,
            muon_weight_decay=(
                args.weight_decay
                if args.muon_weight_decay is None
                else args.muon_weight_decay
            ),
            adam_weight_decay=args.weight_decay,
            momentum=args.muon_momentum,
            betas=(args.beta1, args.beta2),
            eps=args.adam_eps,
            ns_steps=args.muon_ns_steps,
            nesterov=args.muon_nesterov,
        )
    raise ValueError(f"unknown optimizer: {optimizer_name}")


def _set_learning_rates(
    step: int, args: argparse.Namespace, optimizer
) -> tuple[float, float | None]:
    """Set group LRs and return ``(adam_lr, muon_lr)`` for logging."""
    adam_lr = learning_rate(step, args)
    if getattr(args, "optimizer", "adamw") != "muon":
        for group in optimizer.param_groups:
            group["lr"] = adam_lr
        return adam_lr, None
    muon_lr = learning_rate(
        step, args, base_lr=args.muon_lr, min_lr=args.muon_min_lr
    )
    for group in optimizer.param_groups:
        group["lr"] = muon_lr if group.get("use_muon", False) else adam_lr
    return adam_lr, muon_lr


def train(args: argparse.Namespace, *, model_kind: str = "transformer") -> dict:
    _validate_args(args)
    config_cls, model_cls, save_model = _model_api(model_kind)
    data_path, dataset_id, revision = resolve_dataset(args.data)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "metrics.jsonl"
    if not args.resume:
        metrics_path.write_text("", encoding="utf-8")

    print(f"dataset: {data_path}", flush=True)
    index = JsonlIndex.build(data_path, cache_dir=args.cache_dir, rebuild=args.rebuild_index)
    try:
        print(f"indexed records: {index.records:,}", flush=True)
        tokenizer = ByteTokenizer()
        train_indices, eval_indices = split_indices(index.records, args.seed, args.eval_records)
        signature = _data_signature(index, args)

        resume_payload = None
        if args.resume:
            resume_payload = torch.load(args.resume, map_location="cpu", weights_only=False)
            if resume_payload.get("data_signature") != signature:
                raise ValueError(
                    "resume data configuration differs from the checkpoint; use the same "
                    "dataset, batch size, sequence length, seed, shuffle, and split settings"
                )
            cfg = config_cls(**resume_payload["model_config"])
            for name in ("d_model", "n_layers", "n_heads", "d_ff", "dropout"):
                requested = getattr(args, name)
                if requested is not None and requested != getattr(cfg, name):
                    raise ValueError(f"resume {name} differs from the checkpoint")
                setattr(args, name, getattr(cfg, name))
            if model_kind == "ratchet":
                for name in RATCHET_CONFIG_FIELDS:
                    requested = getattr(args, name, None)
                    current = getattr(cfg, name)
                    if name == "bank_rho_min":
                        current = tuple(current)
                        if requested is not None:
                            requested = tuple(requested)
                    if requested is not None and requested != current:
                        raise ValueError(f"resume {name} differs from the checkpoint")
                    setattr(args, name, current)
        else:
            cfg = _new_config(args, tokenizer, config_cls, model_kind)
            for name in ("d_model", "n_layers", "n_heads", "d_ff", "dropout"):
                setattr(args, name, getattr(cfg, name))
            if model_kind == "ratchet":
                for name in RATCHET_CONFIG_FIELDS:
                    setattr(args, name, getattr(cfg, name))

        if args.device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            device = torch.device(args.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available")

        torch.manual_seed(args.seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(args.seed)
        if resume_payload is None:
            model = model_cls(cfg).to(device)
        else:
            model = model_cls(cfg)
            model.load_state_dict(resume_payload["model_state"])
            model.to(device)
            if resume_payload.get("torch_rng_state") is not None:
                torch.set_rng_state(resume_payload["torch_rng_state"].cpu())
            if device.type == "cuda" and resume_payload.get("cuda_rng_state"):
                torch.cuda.set_rng_state_all(
                    [state.cpu() for state in resume_payload["cuda_rng_state"]]
                )

        stream = PackedBatchStream(
            index,
            tokenizer,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            seed=args.seed,
            shuffle=args.shuffle,
            max_records=args.max_records,
            indices=train_indices,
        )
        start_step = 0
        if resume_payload is not None:
            stream.load_state_dict(resume_payload["stream_state"])
            start_step = int(resume_payload["step"])
            if start_step > args.steps:
                raise ValueError(
                    f"checkpoint step {start_step} exceeds requested total steps {args.steps}"
                )

        optimizer = _build_optimizer(model, args)
        if resume_payload is not None:
            saved_optimizer_name = resume_payload.get(
                "optimizer_name",
                resume_payload.get("training_args", {}).get("optimizer", "adamw"),
            )
            if saved_optimizer_name != getattr(args, "optimizer", "adamw"):
                raise ValueError(
                    f"checkpoint uses {saved_optimizer_name!r}, but resume requested "
                    f"{getattr(args, 'optimizer', 'adamw')!r}; use the original optimizer"
                )
            saved_optimizer = resume_payload.get("optimizer_state")
            if saved_optimizer is None:
                raise ValueError("checkpoint has no optimizer state; cannot resume exactly")
            optimizer.load_state_dict(saved_optimizer)
            for state in optimizer.state.values():
                for key, value in state.items():
                    if torch.is_tensor(value):
                        state[key] = value.to(device)

        eval_stream = PackedBatchStream(
            index,
            tokenizer,
            batch_size=args.eval_batch_size,
            seq_len=args.seq_len,
            seed=args.seed + 1_000_003,
            shuffle=True,
            indices=eval_indices,
        )
        eval_batches = [
            torch.from_numpy(eval_stream.next_batch()).long()
            for _ in range(args.eval_batches)
        ]

        latest_path = output_dir / "latest.pt"
        final_path = output_dir / "final.pt"
        best_path = output_dir / "best.pt"
        started = time.time()
        initial_validation = evaluate(model, eval_batches, device)
        best_nll = (
            float(resume_payload.get("best_validation_nll", initial_validation["nll"]))
            if resume_payload is not None
            else initial_validation["nll"]
        )
        best_step = (
            int(resume_payload.get("best_step", start_step))
            if resume_payload is not None
            else start_step
        )

        def save_checkpoint(path: Path, step: int, last_eval: dict) -> None:
            save_model(
                path,
                model,
                step=int(step),
                stream_state=stream.state_dict(),
                data_signature=signature,
                training_args=vars(args).copy(),
                optimizer_state=_cpu(optimizer.state_dict()),
                optimizer_name=getattr(args, "optimizer", "adamw"),
                torch_rng_state=torch.get_rng_state(),
                cuda_rng_state=(
                    torch.cuda.get_rng_state_all() if device.type == "cuda" else []
                ),
                last_eval=last_eval,
                best_validation_nll=best_nll,
                best_step=best_step,
            )

        def log(row: dict) -> None:
            _append_jsonl(metrics_path, row)
            print(json.dumps(row, sort_keys=True), flush=True)

        log({
            "event": "validation",
            "step": start_step,
            "split": "validation",
            **initial_validation,
            "elapsed_sec": time.time() - started,
        })
        if resume_payload is None:
            save_checkpoint(latest_path, start_step, initial_validation)
            save_checkpoint(best_path, start_step, initial_validation)

        config_row = {
            "architecture": model_kind,
            "args": vars(args).copy(),
            "model": asdict(model.cfg),
            "parameters": model.parameter_count(),
            "data": {
                "id": dataset_id,
                "revision": revision,
                "path": str(data_path),
                "records": index.records,
                "index_metadata": index.metadata,
                "signature": signature,
                "split": {
                    "train_records": int(train_indices.size),
                    "eval_records": int(eval_indices.size),
                },
            },
        }
        _write_json(output_dir / "config.json", config_row)

        last_eval = initial_validation
        for step in range(start_step, args.steps):
            lr, muon_lr = _set_learning_rates(step, args, optimizer)
            batch = torch.from_numpy(stream.next_batch()).long().to(device)
            model.train()
            optimizer.zero_grad(set_to_none=True)
            if getattr(model.cfg, "bohning_output", False):
                # Persistent Böhning posteriors observe the true next-token
                # targets only after this forward pass has produced logits.
                logits = model(batch[:, :-1], target_ids=batch[:, 1:])
            else:
                logits = model(batch[:, :-1])
            loss = F.cross_entropy(
                logits.reshape(-1, model.cfg.vocab_size), batch[:, 1:].reshape(-1)
            )
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at step {step + 1}")
            loss.backward()
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip).item())
            optimizer.step()
            completed = step + 1
            tokens_trained = int(stream.sequences_yielded * (args.seq_len - 1))

            if completed % args.log_every == 0 or completed == args.steps:
                row = {
                    "event": "train",
                    "step": completed,
                    "loss": float(loss.item()),
                    "lr": lr,
                    "grad_norm": grad_norm,
                    "epoch": stream.epoch,
                    "records_read": stream.records_read,
                    "tokens_trained": tokens_trained,
                    "elapsed_sec": time.time() - started,
                }
                if muon_lr is not None:
                    row["muon_lr"] = muon_lr
                    row["adam_lr"] = lr
                log(row)
            if completed % args.eval_every == 0 or completed == args.steps:
                validation = evaluate(model, eval_batches, device, return_batches=True)
                batch_nll = validation.pop("batch_nll")
                log({
                    "event": "validation",
                    "step": completed,
                    "split": "validation",
                    **validation,
                    "batch_nll": batch_nll,
                    "elapsed_sec": time.time() - started,
                })
                last_eval = validation
                if validation["nll"] < best_nll:
                    best_nll = validation["nll"]
                    best_step = completed
                    save_checkpoint(best_path, completed, validation)
            if completed % args.checkpoint_every == 0 or completed == args.steps:
                save_checkpoint(latest_path, completed, last_eval)

        # Always leave a final checkpoint, including for a zero-step run or an
        # already-complete resume.  The last evaluation is recomputed so the
        # summary cannot accidentally reuse a training-batch loss.
        final_validation = evaluate(model, eval_batches, device, return_batches=True)
        final_batch_nll = final_validation.pop("batch_nll")
        save_checkpoint(latest_path, args.steps, final_validation)
        shutil.copyfile(latest_path, final_path)
        generation = generate(
            model,
            tokenizer,
            args.generate_prompt,
            args.generate_tokens,
            device,
            temperature=args.temperature,
            top_k=args.top_k,
        ) if args.generate_prompt is not None else {}
        if generation:
            (output_dir / "generation.txt").write_text(generation["text"], encoding="utf-8")
        summary = {
            "status": "complete",
            "dataset": config_row["data"],
            "model": {
                "architecture": model_kind,
                "config": asdict(model.cfg),
                "parameters": model.parameter_count(),
            },
            "training": {
                "steps_completed": int(args.steps),
                "tokens_trained": int(stream.sequences_yielded * (args.seq_len - 1)),
                "elapsed_sec": time.time() - started,
                "initial_validation_nll": initial_validation["nll"],
                "final_validation_nll": final_validation["nll"],
                "best_validation_nll": best_nll,
                "best_step": best_step,
                "batch_size": args.batch_size,
                "eval_batch_size": args.eval_batch_size,
                "seq_len": args.seq_len,
                "device": str(device),
                "optimizer": getattr(args, "optimizer", "adamw"),
                "optimizer_config": {
                    "muon_lr": getattr(args, "muon_lr", None),
                    "muon_min_lr": getattr(args, "muon_min_lr", None),
                    "muon_momentum": getattr(args, "muon_momentum", None),
                    "muon_ns_steps": getattr(args, "muon_ns_steps", None),
                    "muon_nesterov": getattr(args, "muon_nesterov", None),
                    "muon_weight_decay": getattr(args, "muon_weight_decay", None),
                    "adam_lr": args.lr,
                    "adam_min_lr": args.min_lr,
                },
                "final_batch_nll": final_batch_nll,
            },
            "args": vars(args).copy(),
            "generation": generation,
        }
        _write_json(output_dir / "summary.json", summary)
        _write_json(output_dir / "evaluation.json", {
            "checkpoint": str(final_path),
            "step": int(args.steps),
            "split": "arc-lm-fixed-validation",
            **final_validation,
            "batch_nll": final_batch_nll,
        })
        print(f"final validation NLL: {final_validation['nll']:.6f}", flush=True)
        print(f"checkpoint: {final_path}", flush=True)
        return summary
    finally:
        index.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", help="JSONL path or directory; defaults to cached TinyBrain")
    parser.add_argument("--cache-dir", default="data/.arc_cache")
    parser.add_argument("--output-dir", default="runs/transformer/tinybrain")
    parser.add_argument("--rebuild-index", action="store_true")
    parser.add_argument("--resume", help="checkpoint to resume (steps is the total target step)")
    parser.add_argument("--steps", type=int, default=50000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--max-records", type=int, default=None)
    parser.add_argument("--no-shuffle", dest="shuffle", action="store_false", default=True)
    parser.add_argument("--eval-records", type=int, default=256)
    parser.add_argument("--eval-batches", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=4)
    parser.add_argument("--eval-every", type=int, default=1000)
    parser.add_argument("--checkpoint-every", type=int, default=1000)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--device", default=None, help="cuda, cpu, or a specific torch device")

    parser.add_argument("--d-model", type=int, default=None)
    parser.add_argument("--n-layers", type=int, default=None)
    parser.add_argument("--n-heads", type=int, default=None)
    parser.add_argument("--d-ff", type=int, default=None)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--min-lr", type=float, default=3e-5)
    parser.add_argument("--warmup-steps", type=int, default=2000)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument(
        "--optimizer", choices=("adamw", "muon"), default="adamw",
        help="AdamW for all parameters, or hybrid Muon/AdamW",
    )
    parser.add_argument("--muon-lr", type=float, default=0.02)
    parser.add_argument("--muon-min-lr", type=float, default=0.002)
    parser.add_argument("--muon-momentum", type=float, default=0.95)
    parser.add_argument("--muon-ns-steps", type=int, default=5)
    parser.add_argument(
        "--muon-nesterov", action=argparse.BooleanOptionalAction, default=True,
    )
    parser.add_argument(
        "--muon-weight-decay", type=float, default=None,
        help="Muon matrix weight decay; defaults to --weight-decay",
    )
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.95)
    parser.add_argument("--adam-eps", type=float, default=1e-8)
    parser.add_argument("--generate-prompt", default="The mechanism is")
    parser.add_argument("--generate-tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-k", type=int, default=50)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    train(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
