"""Context extension and matched short fine-tuning probes for this run."""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from arc_lm.data import ByteTokenizer, JsonlIndex, PackedBatchStream
from weird_lms.muon import make_muon_optimizer
from weird_lms.ratchet import (
    RatchetConfig,
    RatchetLM,
)
from weird_lms.ratchet import (
    save_model_checkpoint as save_ratchet,
)
from weird_lms.transformer import (
    TransformerConfig,
    TransformerLM,
)
from weird_lms.transformer import (
    save_model_checkpoint as save_transformer,
)
from weird_lms.transformer_train import split_indices

DATA = os.environ.get(
    "WEIRDLMS_DATA",
    "/run/media/qq/Ext2TB/Storage/models/huggingface/hub/datasets--exnivo--tinybrain-base/blobs/ac3bd9855d350266e0f6df78034fc910695a7fcd1f357ee3d7bab459e9169cda",
)
RATCHET = os.environ.get("WEIRDLMS_RATCHET", "runs/ratchet/tinybrain-muon/final.pt")
TRANSFORMER = os.environ.get(
    "WEIRDLMS_TRANSFORMER", "runs/transformer/tinybrain/final.pt"
)


def load_extended(kind, path, seq_len, chunk_size=64):
    if kind not in {"ratchet", "transformer"}:
        raise ValueError(f"unknown model kind: {kind}")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if kind == "ratchet":
        cfg = RatchetConfig(**payload["model_config"])
        cfg.max_seq_len = seq_len
        cfg.chunk_size = chunk_size
        model = RatchetLM(cfg)
        model.load_state_dict(payload["model_state"])
    else:
        old_cfg = TransformerConfig(**payload["model_config"])
        cfg = TransformerConfig(**payload["model_config"])
        cfg.max_seq_len = seq_len
        state = {k: v.clone() for k, v in payload["model_state"].items()}
        if seq_len != old_cfg.max_seq_len:
            old = state["position_embedding.weight"]
            # Linear interpolation of absolute positions is the usual simple
            # extension for this baseline; all positions remain trainable.
            new = F.interpolate(
                old.float().T[None], size=seq_len, mode="linear", align_corners=False
            )[0].T
            state["position_embedding.weight"] = new.to(old.dtype)
        model = TransformerLM(cfg)
        model.load_state_dict(state)
    return model, payload


def make_optimizer(model, kind, payload, optimizer_name):
    args = payload.get("training_args", {})
    if optimizer_name == "muon":
        return make_muon_optimizer(
            model,
            muon_lr=args.get("muon_lr", 0.005),
            adam_lr=args.get("lr", 0.001),
            muon_weight_decay=args.get("muon_weight_decay", 0.0),
            adam_weight_decay=args.get("weight_decay", 0.1),
            momentum=args.get("muon_momentum", 0.95),
            ns_steps=args.get("muon_ns_steps", 5),
            nesterov=args.get("muon_nesterov", True),
        )
    lr = args.get("lr", 3e-4) if optimizer_name == "source" else 3e-4
    return torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=args.get("weight_decay", 0.1)
    )


def set_lr(optimizer, step, steps, kind, payload, optimizer_name):
    args = payload.get("training_args", {})
    warmup = min(200, max(1, steps // 10))

    def schedule(base):
        if step < warmup:
            return base * (step + 1) / warmup
        progress = min((step - warmup) / max(steps - warmup - 1, 1), 1.0)
        return base * 0.1 + 0.9 * base * 0.5 * (1 + math.cos(math.pi * progress))

    if optimizer_name == "muon":
        for group in optimizer.param_groups:
            group["lr"] = schedule(
                args.get("muon_lr", 0.005)
                if group.get("use_muon")
                else args.get("lr", 0.001)
            )
    else:
        base = args.get("lr", 3e-4) if optimizer_name == "source" else 3e-4
        for group in optimizer.param_groups:
            group["lr"] = schedule(base)


@torch.no_grad()
def evaluate(model, batches, device):
    was = model.training
    model.eval()
    total = 0.0
    count = 0
    per = []
    for batch in batches:
        ids = batch.to(device)
        logits = model(ids[:, :-1])
        losses = F.cross_entropy(
            logits.reshape(-1, model.cfg.vocab_size),
            ids[:, 1:].reshape(-1),
            reduction="none",
        )
        total += float(losses.sum())
        count += losses.numel()
        per.append(float(losses.mean()))
    if was:
        model.train()
    return {"nll": total / count, "target_tokens": count, "batch_nll": per}


def run_one(
    kind,
    checkpoint,
    seq_len,
    steps,
    batch_size,
    eval_batches,
    eval_batch_size,
    device,
    output_dir,
    chunk_size=64,
    optimizer_name="source",
    amp=False,
):
    if steps < 1:
        raise ValueError("steps must be positive")
    torch.manual_seed(1337)
    model, payload = load_extended(kind, checkpoint, seq_len, chunk_size)
    model.to(device)
    # Use a fresh optimizer because positional tensors change shape on extension.
    opt = make_optimizer(model, kind, payload, optimizer_name)
    index = JsonlIndex.build(DATA, cache_dir="data/.arc_cache")
    train_indices, eval_indices = split_indices(index.records, 1337, 256)
    train_stream = PackedBatchStream(
        index,
        ByteTokenizer(),
        batch_size=batch_size,
        seq_len=seq_len,
        seed=1337,
        shuffle=True,
        indices=train_indices,
    )
    eval_stream = PackedBatchStream(
        index,
        ByteTokenizer(),
        batch_size=eval_batch_size,
        seq_len=seq_len,
        seed=1337 + 1000003,
        shuffle=True,
        indices=eval_indices,
    )
    eval_data = [
        torch.from_numpy(eval_stream.next_batch()).long() for _ in range(eval_batches)
    ]
    index.close()
    initial = evaluate(model, eval_data, device)
    model.train()
    losses = []
    train_started = time.perf_counter()
    for step in range(steps):
        set_lr(opt, step, steps, kind, payload, optimizer_name)
        batch = torch.from_numpy(train_stream.next_batch()).long().to(device)
        opt.zero_grad(set_to_none=True)
        if amp:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(batch[:, :-1])
                loss = F.cross_entropy(
                    logits.float().reshape(-1, model.cfg.vocab_size),
                    batch[:, 1:].reshape(-1),
                )
        else:
            logits = model(batch[:, :-1])
            loss = F.cross_entropy(
                logits.reshape(-1, model.cfg.vocab_size), batch[:, 1:].reshape(-1)
            )
        if not torch.isfinite(loss):
            raise FloatingPointError(f"nonfinite loss {kind} {seq_len} {step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(float(loss.detach()))
        if step % 100 == 99:
            print(
                f"{kind} seq={seq_len} step={step + 1}/{steps} loss={losses[-1]:.5f}",
                flush=True,
            )
    if device.type == "cuda":
        torch.cuda.synchronize()
    train_elapsed = time.perf_counter() - train_started
    # The loop is timed as a whole; per-step data loading is included, as in the
    # preserved trainer. Model loading and initial evaluation are excluded.
    final = evaluate(model, eval_data, device)
    name = f"{kind}-seq{seq_len}"
    path = Path(output_dir) / f"{name}.pt"
    if kind == "ratchet":
        save_ratchet(
            path, model, step=steps, source_checkpoint=checkpoint, seq_len=seq_len
        )
    else:
        save_transformer(
            path, model, step=steps, source_checkpoint=checkpoint, seq_len=seq_len
        )
    result = {
        "kind": kind,
        "checkpoint": checkpoint,
        "seq_len": seq_len,
        "steps": steps,
        "batch_size": batch_size,
        "eval_batches": eval_batches,
        "eval_batch_size": eval_batch_size,
        "chunk_size": chunk_size if kind == "ratchet" else None,
        "optimizer": optimizer_name,
        "amp": amp,
        "initial": initial,
        "final": final,
        "nll_change": final["nll"] - initial["nll"],
        "target_tokens_trained": steps * batch_size * (seq_len - 1),
        "training_sec": train_elapsed,
        "target_tokens_per_second": steps * batch_size * (seq_len - 1) / train_elapsed,
        "final_checkpoint": str(path),
    }
    print("RESULT " + json.dumps(result), flush=True)
    del model, opt, train_stream, eval_stream, eval_data, batch, logits, loss
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seq-lens", type=int, nargs="+", default=[512, 1024])
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--eval-batches", type=int, default=32)
    p.add_argument("--eval-batch-size", type=int, default=2)
    p.add_argument("--chunk-size", type=int, default=64)
    p.add_argument("--optimizer", choices=["source", "adamw", "muon"], default="source")
    p.add_argument("--amp", action="store_true")
    p.add_argument("--output-dir", default="runs/context-throughput")
    p.add_argument("--output", default="runs/context-throughput/finetune.json")
    args = p.parse_args()
    device = torch.device("cuda")
    results = []
    for seq in args.seq_lens:
        for kind, ckpt in [("transformer", TRANSFORMER), ("ratchet", RATCHET)]:
            opt = args.optimizer
            if opt == "source":
                opt = "muon" if kind == "ratchet" else "adamw"
            print(f"START {kind} seq={seq} optimizer={opt}", flush=True)
            t = time.perf_counter()
            r = run_one(
                kind,
                ckpt,
                seq,
                args.steps,
                args.batch_size,
                args.eval_batches,
                args.eval_batch_size,
                device,
                args.output_dir,
                args.chunk_size,
                opt,
                args.amp,
            )
            r["wall_sec"] = time.perf_counter() - t
            results.append(r)
            Path(args.output).parent.mkdir(parents=True, exist_ok=True)
            Path(args.output).write_text(json.dumps(results, indent=2) + "\n")
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
