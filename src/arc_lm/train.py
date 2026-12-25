"""Train ARC-LM on the cached TinyBrain JSONL dataset.

Run from the repository root with the requested conda environment, for example:

    conda run -n pytorch314 python -m arc_lm.train --steps 2000

The data path defaults to the local Hugging Face snapshot; no network access is
used.  Checkpoints contain the model configuration, weights, data-stream state,
and RNG states so an interrupted run can be resumed.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .arc_lm import (
    DEFAULT_POLES,
    RICH_POLES,
    CortexConfig,
    CortexLM,
    apply_adam_update,
    apply_update,
    compute_update,
    generate,
)
from .data import ByteTokenizer, JsonlIndex, PackedBatchStream

DATASET_ID = "exnivo/tinybrain-base"
DATASET_FILENAME = "tinybrain_pretrain.jsonl"

# These fields do not change parameter or trace-buffer shapes and can therefore
# be tuned on a resume. Omitted flags retain the checkpoint value; explicit flags are an
# intentional update-rule/forward-pass change, not a silent no-op.
_RESUMABLE_CONFIG_FIELDS = (
    "gain", "damping", "free_sweeps", "nudge_sweeps", "beta",
    "logit_scale", "two_sided", "weight_clip",
)


def find_cached_dataset() -> tuple[Path, str | None]:
    """Find TinyBrain in HF_HOME without contacting the network."""
    hf_home = Path(os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface")))
    repo = hf_home / "hub" / "datasets--exnivo--tinybrain-base"
    revision = None
    ref = repo / "refs" / "main"
    if ref.exists():
        revision = ref.read_text(encoding="utf-8").strip()
        candidate = repo / "snapshots" / revision / DATASET_FILENAME
        if candidate.exists():
            return candidate, revision
    candidates = sorted(repo.glob(f"snapshots/*/{DATASET_FILENAME}"))
    if not candidates:
        raise FileNotFoundError(
            f"Could not find {DATASET_ID} in {repo}. Pass --data /path/to/{DATASET_FILENAME}."
        )
    return candidates[-1], candidates[-1].parent.name


def resolve_dataset(data_arg: str | None) -> tuple[Path, str, str | None]:
    if data_arg is None:
        path, revision = find_cached_dataset()
        return path.resolve(), DATASET_ID, revision
    path = Path(data_arg).expanduser()
    if path.is_dir():
        path = path / DATASET_FILENAME
    return path.resolve(), "local", None


def load_checkpoint(path: str | os.PathLike[str], device: torch.device | str = "cpu"):
    """Load a trusted ARC-LM checkpoint and return (model, payload)."""
    payload = torch.load(path, map_location="cpu", weights_only=False)
    cfg = CortexConfig(**payload["model_config"])
    model = CortexLM(cfg)
    model.load_state_dict(payload["model_state"])
    model.to(device)
    return model, payload


def _atomic_torch_save(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def _optimizer_state_to_cpu(state: dict | None) -> dict | None:
    if state is None:
        return None
    return {
        'step': int(state.get('step', 0)),
        'first_moment': {k: v.detach().cpu() for k, v in state.get('first_moment', {}).items()},
        'second_moment': {k: v.detach().cpu() for k, v in state.get('second_moment', {}).items()},
    }


def _optimizer_state_to_device(state: dict, device: torch.device) -> dict:
    return {
        'step': int(state.get('step', 0)),
        'first_moment': {k: v.to(device) for k, v in state.get('first_moment', {}).items()},
        'second_moment': {k: v.to(device) for k, v in state.get('second_moment', {}).items()},
    }


def _save_checkpoint(path: Path, model: CortexLM, step: int, stream: PackedBatchStream,
                     data_signature: dict, args: argparse.Namespace,
                     optimizer_state: dict | None = None) -> None:
    cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
    payload = {
        "format_version": 1,
        "step": int(step),
        "model_config": asdict(model.cfg),
        # CPU tensors make checkpoints portable and avoid retaining GPU memory.
        "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "stream_state": stream.state_dict(),
        "data_signature": data_signature,
        "training_args": vars(args).copy(),
        "optimizer_name": getattr(args, 'optimizer', 'sgd'),
        "optimizer_state": _optimizer_state_to_cpu(optimizer_state),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state": cuda_rng,
    }
    _atomic_torch_save(payload, path)


def _validation_loss(model: CortexLM, batches: list[torch.Tensor]) -> float:
    losses = []
    for tokens in batches:
        logits = model(tokens)
        loss = F.cross_entropy(
            logits.reshape(-1, model.cfg.vocab_size),
            tokens[:, 1:].reshape(-1),
        )
        losses.append(float(loss))
    return float(sum(losses) / len(losses))


def _write_jsonl(path: Path, record: dict) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")


def _split_indices(records: int, seed: int, requested_eval_records: int) -> tuple[np.ndarray, np.ndarray]:
    if records < 2:
        raise ValueError("at least two records are needed for train/validation splits")
    if requested_eval_records <= 0:
        raise ValueError("eval_records must be positive")
    # Keep the validation set small even for tiny custom test datasets.
    eval_count = min(requested_eval_records, max(1, records // 10), records - 1)
    rng = np.random.default_rng(np.random.SeedSequence([seed, 0xA2C]))
    permutation = rng.permutation(records)
    return permutation[eval_count:].copy(), permutation[:eval_count].copy()


def estimate_output_bias(index: JsonlIndex, tokenizer: ByteTokenizer,
                         train_indices: np.ndarray, seed: int,
                         sample_records: int = 4096) -> torch.Tensor:
    """Estimate a smoothed byte unigram prior using training records only."""
    if sample_records <= 0:
        raise ValueError("bias_init_records must be positive")
    if train_indices.size == 0:
        raise ValueError("cannot initialize output bias from an empty training split")
    count = min(sample_records, int(train_indices.size))
    rng = np.random.default_rng(np.random.SeedSequence([seed, 0xB1A5]))
    selected = rng.choice(train_indices, size=count, replace=False)
    counts = np.zeros(tokenizer.vocab_size, dtype=np.float64)
    for record_index in selected:
        tokens = tokenizer.encode(index.read_text(int(record_index)))
        counts += np.bincount(tokens, minlength=tokenizer.vocab_size)
    # Add-one smoothing keeps rare bytes and EOS finite, including when the
    # sample happens not to contain them.
    probs = (counts + 1.0) / (counts.sum() + tokenizer.vocab_size)
    return torch.log(torch.from_numpy(probs).float())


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


def _generation(model: CortexLM, tokenizer: ByteTokenizer, prompt: str,
                n_new: int, device: torch.device) -> tuple[str, list[float]]:
    prompt_ids = tokenizer.encode(prompt, add_eos=False)
    if prompt_ids.size == 0:
        raise ValueError("generation prompt must not be empty")
    prompt_tensor = torch.from_numpy(prompt_ids).long().unsqueeze(0).to(device)
    new_tokens, logps = generate(
        model, prompt_tensor, n_new=n_new, temperature=1.0,
        top_k=min(50, model.cfg.vocab_size),
    )
    text = tokenizer.decode(new_tokens[0].tolist())
    return text, [float(x) for x in logps[0].tolist()]


def train(args: argparse.Namespace) -> dict:
    if args.steps < 0:
        raise ValueError("steps must be non-negative")
    if args.eval_batches <= 0:
        raise ValueError("eval_batches must be positive")
    if args.eval_every <= 0 or args.checkpoint_every <= 0 or args.log_every <= 0:
        raise ValueError("logging/evaluation/checkpoint intervals must be positive")

    data_path, dataset_id, revision = resolve_dataset(args.data)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "metrics.jsonl"
    if not args.resume:
        metrics_path.write_text("", encoding="utf-8")

    print(f"dataset: {data_path}", flush=True)
    index = JsonlIndex.build(data_path, cache_dir=args.cache_dir, rebuild=args.rebuild_index)
    print(f"indexed records: {index.records:,}", flush=True)
    tokenizer = ByteTokenizer()
    train_indices, eval_indices = _split_indices(index.records, args.seed, args.eval_records)
    signature = _data_signature(index, args)
    if args.init_output_bias:
        # The initialization flag implies the optional readout parameter.
        args.output_bias = True

    resume_payload = None
    defaults = CortexConfig(vocab_size=tokenizer.vocab_size)
    if args.resume:
        resume_payload = torch.load(args.resume, map_location="cpu", weights_only=False)
        saved_signature = resume_payload.get("data_signature")
        if saved_signature != signature:
            raise ValueError(
                "resume data configuration differs from the checkpoint; use the same "
                "dataset, batch size, sequence length, seed, shuffle, and split settings"
            )
        saved_optimizer = resume_payload.get('optimizer_name', 'sgd')
        if saved_optimizer != args.optimizer:
            raise ValueError(
                f"resume optimizer differs from the checkpoint ({saved_optimizer} != {args.optimizer})"
            )
        cfg = CortexConfig(**resume_payload["model_config"])
        for name in ("d_model", "n_layers", "chunk"):
            requested = getattr(args, name, None)
            if requested is not None and requested != getattr(cfg, name):
                raise ValueError(
                    f"resume {name} differs from the checkpoint; parameter/trace-buffer "
                    "shapes cannot be changed by a resume"
                )
        if args.output_bias and not cfg.output_bias:
            raise ValueError("cannot add output_bias by resume; train a fresh output-bias model")
        for name in _RESUMABLE_CONFIG_FIELDS:
            value = getattr(args, name, None)
            if value is not None:
                setattr(cfg, name, value)
    else:
        cfg = CortexConfig(
            vocab_size=tokenizer.vocab_size,
            poles=RICH_POLES if (args.pole_set or 'default') == 'rich' else DEFAULT_POLES,
            d_model=args.d_model if args.d_model is not None else 256,
            n_layers=args.n_layers if args.n_layers is not None else 4,
            gain=args.gain if args.gain is not None else defaults.gain,
            damping=args.damping if args.damping is not None else defaults.damping,
            free_sweeps=(args.free_sweeps if args.free_sweeps is not None else defaults.free_sweeps),
            nudge_sweeps=(args.nudge_sweeps if args.nudge_sweeps is not None else defaults.nudge_sweeps),
            beta=args.beta if args.beta is not None else defaults.beta,
            chunk=args.chunk if args.chunk is not None else defaults.chunk,
            logit_scale=(args.logit_scale if args.logit_scale is not None else defaults.logit_scale),
            two_sided=(args.two_sided if args.two_sided is not None else defaults.two_sided),
            weight_clip=(args.weight_clip if args.weight_clip is not None else defaults.weight_clip),
            output_bias=args.output_bias,
        )
    # Record effective values, including inherited checkpoint values and
    # explicit resume overrides, in summaries and subsequent checkpoints.
    for name in (*_RESUMABLE_CONFIG_FIELDS, "d_model", "n_layers", "chunk"):
        setattr(args, name, getattr(cfg, name))
    # Keep CLI metadata faithful when resuming a checkpoint whose config was
    # saved with optional readout/pole settings.  An explicitly requested
    # different pole set is an error rather than a silent no-op.
    saved_poles = tuple(tuple(float(x) for x in pole) for pole in cfg.poles)
    if resume_payload is not None and args.pole_set is not None:
        requested_poles = RICH_POLES if args.pole_set == 'rich' else DEFAULT_POLES
        if saved_poles != requested_poles:
            raise ValueError("resume pole set differs from the checkpoint; use --pole-set rich for this checkpoint")
    if saved_poles == RICH_POLES:
        args.pole_set = 'rich'
    elif saved_poles == DEFAULT_POLES:
        args.pole_set = 'default'
    else:
        args.pole_set = 'custom'
    args.output_bias = bool(cfg.output_bias)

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
        model = CortexLM(cfg).to(device)
        if args.init_output_bias:
            prior = estimate_output_bias(
                index, tokenizer, train_indices, args.seed, args.bias_init_records,
            )
            with torch.no_grad():
                model.output_bias.copy_(prior.to(device))
    else:
        if args.init_output_bias:
            raise ValueError("--init-output-bias is only for fresh runs; resume uses the saved weights")
        model = CortexLM(cfg)
        model.load_state_dict(resume_payload["model_state"])
        model.to(device)
        torch.set_rng_state(resume_payload["torch_rng_state"].cpu())
        if device.type == "cuda" and resume_payload.get("cuda_rng_state"):
            torch.cuda.set_rng_state_all([x.cpu() for x in resume_payload["cuda_rng_state"]])

    stream = PackedBatchStream(
        index, tokenizer, batch_size=args.batch_size, seq_len=args.seq_len,
        seed=args.seed, shuffle=args.shuffle, max_records=args.max_records,
        indices=train_indices,
    )
    start_step = 0
    if resume_payload is not None:
        stream.load_state_dict(resume_payload["stream_state"])
        start_step = int(resume_payload["step"])
        if start_step > args.steps:
            raise ValueError(f"checkpoint step {start_step} exceeds requested total steps {args.steps}")

    optimizer_state = None
    if args.optimizer == 'adam':
        if resume_payload is None:
            optimizer_state = {'step': 0, 'first_moment': {}, 'second_moment': {}}
        else:
            saved_state = resume_payload.get('optimizer_state')
            if saved_state is None:
                raise ValueError("Adam checkpoint has no optimizer state; cannot resume it exactly")
            optimizer_state = _optimizer_state_to_device(saved_state, device)
            if int(optimizer_state.get('step', 0)) != start_step:
                raise ValueError("optimizer step does not match the model/data checkpoint step")

    # A fixed, disjoint validation sample makes validation comparable across steps.
    # Validation batching is independent of training batch size so experiments
    # can change the latter without changing the eval tensors.
    eval_batch_size = args.eval_batch_size or args.batch_size
    if eval_batch_size <= 0:
        raise ValueError("eval_batch_size must be positive")
    eval_stream = PackedBatchStream(
        index, tokenizer, batch_size=eval_batch_size, seq_len=args.seq_len,
        seed=args.seed + 1_000_003, shuffle=True, indices=eval_indices,
    )
    eval_batches = [
        torch.from_numpy(eval_stream.next_batch()).long().to(device)
        for _ in range(args.eval_batches)
    ]

    latest_path = output_dir / "latest.pt"
    final_path = output_dir / "final.pt"
    started = time.time()

    def save_latest(step: int) -> None:
        _save_checkpoint(latest_path, model, step, stream, signature, args, optimizer_state)

    def log(record: dict) -> None:
        _write_jsonl(metrics_path, record)
        print(json.dumps(record, sort_keys=True), flush=True)

    initial_validation = _validation_loss(model, eval_batches)
    log({
        "event": "validation", "step": start_step, "split": "validation",
        "nll": initial_validation, "elapsed_sec": time.time() - started,
    })
    if resume_payload is None:
        save_latest(start_step)

    for step in range(start_step, args.steps):
        batch_np = stream.next_batch()
        batch = torch.from_numpy(batch_np).long().to(device)
        update = compute_update(model, batch)
        if not all(torch.isfinite(value).all().item() for value in update.deltas.values()):
            raise FloatingPointError(f"non-finite update at step {step + 1}")
        if args.optimizer == 'adam':
            group_trust = {'W': args.w_trust} if args.w_trust is not None else None
            apply_adam_update(
                model, update, optimizer_state, lr=args.adam_lr, trust=args.trust,
                group_trust=group_trust, decay=args.weight_decay,
            )
        else:
            apply_update(model, update, lr=args.lr, trust=args.trust, decay=args.weight_decay)
        completed = step + 1

        if completed % args.log_every == 0 or completed == args.steps:
            log({
                "event": "train", "step": completed,
                **{k: float(v) for k, v in update.stats.items()},
                "epoch": stream.epoch,
                "records_read": stream.records_read,
                "tokens_trained": stream.sequences_yielded * (args.seq_len - 1),
                "elapsed_sec": time.time() - started,
            })
        if completed % args.eval_every == 0 or completed == args.steps:
            validation = _validation_loss(model, eval_batches)
            log({
                "event": "validation", "step": completed, "split": "validation",
                "nll": validation, "elapsed_sec": time.time() - started,
            })
        if completed % args.checkpoint_every == 0 or completed == args.steps:
            save_latest(completed)

    # Always leave a final checkpoint, including for a zero-step smoke run.
    save_latest(args.steps)
    shutil.copyfile(latest_path, final_path)
    final_validation = _validation_loss(model, eval_batches)
    summary = {
        "dataset": {
            "id": dataset_id, "path": str(data_path), "revision": revision,
            "records": index.records, "index_metadata": index.metadata,
        },
        "model": {
            "config": asdict(model.cfg),
            "parameters": sum(p.numel() for p in model.parameters()),
        },
        "training": {
            "steps_completed": int(args.steps),
            "tokens_trained": int(stream.sequences_yielded * (args.seq_len - 1)),
            "elapsed_sec": time.time() - started,
            "initial_validation_nll": initial_validation,
            "final_validation_nll": final_validation,
            "batch_size": args.batch_size,
            "eval_batch_size": eval_batch_size,
            "seq_len": args.seq_len,
            "device": str(device),
            "optimizer": args.optimizer,
            "pole_set": args.pole_set,
        },
        "fixes": [
            "Corrected skip-drive layer indexing in relax().",
            "Included logit_scale in nudge and readout derivatives.",
            "Made generation relaxation match the training forward pass.",
            "Fixed zero-norm trust regions freezing zero-initialized biases.",
            "Added optional output-bias priors and resumable adaptive contrastive updates.",
            "Made generation use the shared drive and readout paths.",
        ],
        "args": vars(args).copy(),
    }
    if args.generate_prompt is not None:
        text, logps = _generation(model, tokenizer, args.generate_prompt, args.generate_tokens, device)
        (output_dir / "generation.txt").write_text(text, encoding="utf-8")
        summary["generation"] = {"prompt": args.generate_prompt, "text": text, "logps": logps}
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(f"final validation NLL: {final_validation:.6f}", flush=True)
    print(f"checkpoint: {final_path}", flush=True)
    index.close()
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", help="JSONL path or directory; defaults to cached TinyBrain")
    parser.add_argument("--cache-dir", default=".arc_cache", help="offset-index cache directory")
    parser.add_argument("--output-dir", default="runs/arc-lm/tinybrain")
    parser.add_argument("--rebuild-index", action="store_true")
    parser.add_argument("--resume", help="checkpoint to resume (steps is the total target step)")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--max-records", type=int, default=None,
                        help="optional per-epoch record cap for a smaller experiment")
    parser.add_argument("--no-shuffle", dest="shuffle", action="store_false", default=True)
    parser.add_argument("--eval-records", type=int, default=256)
    parser.add_argument("--eval-batches", type=int, default=2)
    parser.add_argument("--eval-batch-size", type=int, default=None,
                        help="validation batch size; defaults to the training batch size")
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--checkpoint-every", type=int, default=100)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--device", default=None, help="cuda, cpu, or a specific torch device")
    parser.add_argument("--optimizer", choices=("sgd", "adam"), default="sgd")
    parser.add_argument("--lr", type=float, default=1.0,
                        help="learning rate for the legacy contrastive SGD update")
    parser.add_argument("--adam-lr", type=float, default=1e-3,
                        help="learning rate for adaptive contrastive updates")
    parser.add_argument("--trust", type=float, default=0.05)
    parser.add_argument("--w-trust", type=float, default=None,
                        help="separate actual-step trust cap for W with Adam; 0 freezes its step (projection still runs); omitted uses --trust")
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--pole-set", choices=("default", "rich"), default=None,
                        help="fixed temporal basis; rich adds high-frequency poles (resume defaults to checkpoint)")
    # None means "use the fresh default" or "inherit the checkpoint on
    # resume". This distinction makes explicit update tuning possible.
    parser.add_argument("--d-model", type=int, default=None)
    parser.add_argument("--n-layers", type=int, default=None)
    parser.add_argument("--gain", type=float, default=None)
    parser.add_argument("--damping", type=float, default=None)
    parser.add_argument("--free-sweeps", type=int, default=None)
    parser.add_argument("--nudge-sweeps", type=int, default=None)
    parser.add_argument("--beta", type=float, default=None,
                        help="contrastive nudge strength; explicit values override a resumed checkpoint")
    parser.add_argument("--chunk", type=int, default=None)
    parser.add_argument("--logit-scale", type=float, default=None)
    parser.add_argument("--two-sided", dest="two_sided", action="store_true", default=None)
    parser.add_argument("--one-sided", dest="two_sided", action="store_false",
                        help="use a one-sided nudge (higher finite-beta bias)")
    parser.add_argument("--weight-clip", type=float, default=None,
                        help="clip absolute per-token update weights")
    parser.add_argument("--output-bias", action="store_true",
                        help="add a learned final-logit byte/unigram prior")
    parser.add_argument("--init-output-bias", action="store_true",
                        help="initialize the output bias from a training-only unigram sample")
    parser.add_argument("--bias-init-records", type=int, default=4096,
                        help="number of random training records used by --init-output-bias")
    parser.add_argument("--generate-prompt", default=None)
    parser.add_argument("--generate-tokens", type=int, default=32)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    train(args)


if __name__ == "__main__":
    main()
