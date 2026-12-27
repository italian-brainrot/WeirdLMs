"""Controlled training-throughput and optimization probes for WeirdLMs.

The timing loop is forward + cross-entropy + backward + gradient clipping +
optimizer step on a fixed random batch.  It excludes dataset loading and
validation.  Fine-tuning wall times in ``finetune.json`` include the real packed
stream and are the end-to-end reference for the quality experiments.
"""

from __future__ import annotations

import argparse
import gc
import json
import statistics
import time
import traceback
from pathlib import Path

import torch
import torch.nn.functional as F

from weird_lms.muon import make_muon_optimizer
from weird_lms.ratchet import RatchetConfig, RatchetLM
from weird_lms.transformer import TransformerConfig, TransformerLM


def make_model(kind: str, seq_len: int, chunk_size: int, attn_every: int):
    if kind == "transformer":
        return TransformerLM(TransformerConfig(max_seq_len=seq_len))
    return RatchetLM(
        RatchetConfig(
            max_seq_len=seq_len,
            chunk_size=chunk_size,
            attn_every=attn_every,
        )
    )


def make_optimizer(model, name: str):
    if name == "muon":
        return make_muon_optimizer(
            model,
            muon_lr=0.005,
            adam_lr=0.001,
            muon_weight_decay=0.0,
            adam_weight_decay=0.1,
            momentum=0.95,
            ns_steps=5,
            nesterov=True,
        )
    return torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.1)


def run_once(
    *,
    kind: str,
    seq_len: int,
    batch_size: int,
    chunk_size: int = 64,
    attn_every: int = 2,
    optimizer: str = "adamw",
    amp: bool = False,
    compile_model: bool = False,
    warmup: int = 3,
    steps: int = 12,
) -> dict:
    device = torch.device("cuda")
    torch.manual_seed(1234)
    model = make_model(kind, seq_len, chunk_size, attn_every).to(device)
    opt = make_optimizer(model, optimizer)
    ids = torch.randint(0, model.cfg.vocab_size, (batch_size, seq_len), device=device)
    input_ids, targets = ids[:, :-1], ids[:, 1:]
    forward_model = torch.compile(model) if compile_model else model
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    def step():
        opt.zero_grad(set_to_none=True)
        if amp:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = forward_model(input_ids)
                loss = F.cross_entropy(
                    logits.float().reshape(-1, model.cfg.vocab_size),
                    targets.reshape(-1),
                )
        else:
            logits = forward_model(input_ids)
            loss = F.cross_entropy(
                logits.reshape(-1, model.cfg.vocab_size), targets.reshape(-1)
            )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        return float(loss.detach())

    try:
        started = time.perf_counter()
        for _ in range(warmup):
            step()
        torch.cuda.synchronize()
        warmup_sec = time.perf_counter() - started
        samples = []
        timed_losses = []
        for _ in range(steps):
            started = time.perf_counter()
            timed_losses.append(step())
            torch.cuda.synchronize()
            samples.append(time.perf_counter() - started)
        # Discard the first two timed samples to reduce residual warmup effects.
        measured = samples[2:]
        median_sec = statistics.median(measured)
        return {
            "kind": kind,
            "seq_len": seq_len,
            "input_len": seq_len - 1,
            "batch_size": batch_size,
            "chunk_size": chunk_size if kind == "ratchet" else None,
            "attn_every": attn_every if kind == "ratchet" else None,
            "optimizer": optimizer,
            "amp_bf16": amp,
            "compile": compile_model,
            "parameters": model.parameter_count(),
            "warmup_sec": warmup_sec,
            "seconds_median": median_sec,
            "seconds_mean": statistics.mean(measured),
            "steps_per_second": 1.0 / median_sec,
            "target_tokens_per_second": batch_size * (seq_len - 1) / median_sec,
            "peak_memory_mib": torch.cuda.max_memory_allocated() / 2**20,
            "loss": statistics.mean(timed_losses),
            "timed_seconds": measured,
        }
    except Exception as exc:  # noqa: BLE001 - retain partial results after OOM.
        return {
            "kind": kind,
            "seq_len": seq_len,
            "batch_size": batch_size,
            "chunk_size": chunk_size if kind == "ratchet" else None,
            "optimizer": optimizer,
            "amp_bf16": amp,
            "compile": compile_model,
            "error": repr(exc),
            "traceback": traceback.format_exc(),
        }
    finally:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def configurations(include_compile: bool = False) -> list[dict]:
    configs = []
    for seq in (256, 512, 1024):
        for amp in (False, True):
            configs.append(
                {"kind": "transformer", "seq_len": seq, "batch_size": 8, "amp": amp}
            )
        for chunk in (64, 128):
            configs.append(
                {
                    "kind": "ratchet",
                    "seq_len": seq,
                    "batch_size": 8,
                    "chunk_size": chunk,
                }
            )
        configs.append(
            {
                "kind": "ratchet",
                "seq_len": seq,
                "batch_size": 8,
                "chunk_size": 64,
                "amp": True,
            }
        )
        configs.append(
            {
                "kind": "ratchet",
                "seq_len": seq,
                "batch_size": 8,
                "chunk_size": 64,
                "optimizer": "muon",
            }
        )
    # Small-batch long-context probes; batch 8 at 2048 is not a safe default on
    # this 12 GiB card, especially for the attention backward pass.
    for kind in ("transformer", "ratchet"):
        for amp in (False, True) if kind == "transformer" else (False,):
            configs.append(
                {
                    "kind": kind,
                    "seq_len": 2048,
                    "batch_size": 1,
                    "amp": amp,
                    "chunk_size": 64,
                }
            )
    configs.append(
        {"kind": "ratchet", "seq_len": 2048, "batch_size": 1, "chunk_size": 128}
    )
    if include_compile:
        for kind, seq, chunk in (
            ("ratchet", 256, 64),
            ("ratchet", 512, 64),
            ("ratchet", 1024, 128),
            ("transformer", 1024, 64),
        ):
            configs.append(
                {
                    "kind": kind,
                    "seq_len": seq,
                    "batch_size": 8,
                    "chunk_size": chunk,
                    "compile_model": True,
                }
            )
    return configs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="runs/context-throughput/throughput.json")
    parser.add_argument("--include-compile", action="store_true")
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this benchmark")
    configs = configurations(args.include_compile or args.compile_only)
    if args.compile_only:
        configs = [config for config in configs if config.get("compile_model")]
    results = []
    for index, config in enumerate(configs, 1):
        print(f"[{index}/{len(configs)}] {config}", flush=True)
        repeats = [run_once(**config) for _ in range(args.repeats)]
        row = {"config": config, "repeats": repeats}
        valid = [r for r in repeats if "seconds_median" in r]
        if valid:
            row["seconds_median"] = statistics.median(
                r["seconds_median"] for r in valid
            )
            row["target_tokens_per_second"] = statistics.median(
                r["target_tokens_per_second"] for r in valid
            )
            row["peak_memory_mib"] = max(r["peak_memory_mib"] for r in valid)
        results.append(row)
        print(json.dumps(row), flush=True)
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "hardware": {
                "gpu": torch.cuda.get_device_name(0),
                "capability": list(torch.cuda.get_device_capability(0)),
                "torch": torch.__version__,
            },
            "method": "median of repeated forward/backward/optimizer steps; random fixed batch; no data/eval",
            "results": results,
        }
        output.write_text(json.dumps(payload, indent=2) + "\n")
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
