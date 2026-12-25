"""Autograd reference and diagnostics for ARC-LM batch updates.

The training path deliberately uses :func:`arc_lm.arc_lm.compute_update` without
autograd.  This module is for validation and research only: it differentiates
the *same finite-sweep* forward computation and returns the exact descent
 direction for that computational graph.  It is not a second training rule.

The distinction between "exact" and "perfect" matters here.  The reference is
exact for the finite number of relaxation sweeps used by the model.  A fully
converged free fixed point is the limit in which the contrastive update should
approach the exact likelihood gradient as beta approaches zero.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from .arc_lm import CortexLM, _align, compute_update
from .data import ByteTokenizer, JsonlIndex, PackedBatchStream


def _literal_scan(model: CortexLM, x: torch.Tensor) -> torch.Tensor:
    """Differentiable literal recurrence, independent of the chunked scan."""
    B, T, G, D = x.shape
    state = torch.zeros(B, G, D, dtype=x.dtype, device=x.device)
    states = []
    for t in range(T):
        state = model.lam[None, :, None] * state + model.trace_scale[None, :, None] * x[:, t]
        states.append(state)
    return torch.stack(states, dim=1) if states else x.clone()


def _reference_forward(
    model: CortexLM,
    tokens: torch.Tensor,
    mask: torch.Tensor | None,
    weights: torch.Tensor | None,
    targets: torch.Tensor | None,
    normalize: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Build the differentiable free-phase loss and its target weights."""
    cfg = model.cfg
    B, T = tokens.shape
    if T < 2:
        raise ValueError("tokens must contain at least two positions")
    inp = tokens[:, :-1]
    tgt = tokens[:, 1:] if targets is None else targets
    if tgt.shape != (B, T - 1):
        raise ValueError(f"targets must have shape {(B, T - 1)}, got {tuple(tgt.shape)}")

    e = model.E[inp]
    x = e.unsqueeze(2).expand(B, T - 1, model.G, cfg.d_model).to(torch.complex64)
    m = _literal_scan(model, x)
    c = torch.stack([m.real, m.imag], dim=3).reshape(
        B, T - 1, 2 * model.G * cfg.d_model
    )
    z = torch.tanh(c @ model.Q.t())
    u = (z @ model.P.t() + model.b.reshape(-1)).view(
        B, T - 1, cfg.n_layers - 1, cfg.d_model
    )

    # Keep each relaxation state in a list rather than using the model's
    # no-grad relax() method.  This is intentionally a literal reference.
    h = [
        torch.zeros(B, T - 1, cfg.d_model, dtype=z.dtype, device=z.device)
        for _ in range(cfg.n_layers)
    ]
    alpha = cfg.damping
    for iteration in range(cfg.free_sweeps):
        order = (
            range(cfg.n_layers)
            if iteration % 2 == 0
            else range(cfg.n_layers - 1, -1, -1)
        )
        for layer in order:
            pre = torch.matmul(z if layer == 0 else h[layer - 1], model.W[layer].t())
            if layer < cfg.n_layers - 1:
                pre = pre + torch.matmul(h[layer + 1], model.W[layer + 1])
            if layer > 0:
                pre = pre + u[:, :, layer - 1]
            h[layer] = (1.0 - alpha) * h[layer] + alpha * torch.tanh(pre)
    h = torch.stack(h, dim=2)
    logits = (h[:, :, -1] @ model.O.t()) * cfg.logit_scale
    if model.output_bias is not None:
        logits = logits + model.output_bias

    nll = -F.log_softmax(logits, dim=-1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
    w = torch.ones(B, T - 1, device=tokens.device, dtype=torch.float32)
    m_ = _align(mask, T, B)
    if m_ is not None:
        w = w * m_.to(device=tokens.device, dtype=torch.float32)
    w_ = _align(weights, T, B)
    if w_ is not None:
        w = w * w_.to(device=tokens.device, dtype=torch.float32)
    w = w.clamp(-cfg.weight_clip, cfg.weight_clip)
    abs_sum = w.abs().sum()
    weighted_sum = (nll * w).sum()
    if normalize:
        # This is the exact normalization used by compute_update: the
        # clamp also makes an empty weighted batch a zero update.
        loss = weighted_sum / abs_sum.clamp(min=1.0)
    else:
        # normalize=False means an unnormalized batch sum, not a mean over
        # the absolute weights.
        loss = weighted_sum
    return loss, nll, w, float(abs_sum)


def autograd_update(
    model: CortexLM,
    tokens: torch.Tensor,
    mask: torch.Tensor | None = None,
    weights: torch.Tensor | None = None,
    targets: torch.Tensor | None = None,
    normalize: bool = True,
) -> dict[str, Any]:
    """Return exact descent deltas for the current finite-sweep model graph.

    The returned dictionary has the same parameter keys and normalization
    convention as ``compute_update``.  It uses ``torch.autograd.grad`` rather
    than ``backward`` so auditing does not populate or modify ``.grad`` fields.
    """
    params = dict(model.named_parameters())
    with torch.enable_grad():
        loss, nll, w, abs_sum = _reference_forward(
            model, tokens, mask, weights, targets, normalize
        )
        if loss.requires_grad:
            grads = torch.autograd.grad(
                loss, tuple(params.values()), allow_unused=True
            )
        else:
            grads = tuple(None for _ in params)
    deltas = {
        name: (-grad.detach() if grad is not None else torch.zeros_like(parameter))
        for (name, parameter), grad in zip(params.items(), grads)
    }
    return {
        "deltas": deltas,
        "loss": float(loss.detach()),
        "nll": float(nll.detach().mean()),
        "weighted_nll": float((nll.detach() * w.detach()).sum() / max(abs_sum, 1.0)),
        "n_train": float(max(abs_sum, 1.0)),
        "weights": w.detach(),
    }


def _one_metric(actual: torch.Tensor, expected: torch.Tensor) -> dict[str, float]:
    actual = actual.detach().float().flatten()
    expected = expected.detach().float().flatten()
    actual_norm = float(actual.norm())
    expected_norm = float(expected.norm())
    error_norm = float((actual - expected).norm())
    if actual_norm == 0.0 and expected_norm == 0.0:
        cosine = 1.0
    elif actual_norm == 0.0 or expected_norm == 0.0:
        cosine = 0.0
    else:
        cosine = float(F.cosine_similarity(actual, expected, dim=0))
    cosine = max(-1.0, min(1.0, cosine))
    return {
        "cosine": cosine,
        "relative_l2": error_norm / max(expected_norm, 1e-12),
        "error_norm": error_norm,
        "actual_norm": actual_norm,
        "reference_norm": expected_norm,
        "dot": float(actual.dot(expected)),
    }


def _aggregate(metrics: dict[str, dict[str, float]], names: list[str]) -> dict[str, float]:
    present = [name for name in names if name in metrics]
    if not present:
        return {"relative_l2": 0.0, "cosine": 1.0}
    error = math.sqrt(sum(metrics[name]["error_norm"] ** 2 for name in present))
    reference = math.sqrt(sum(metrics[name]["reference_norm"] ** 2 for name in present))
    dots = sum(metrics[name]["dot"] for name in present)
    actual = math.sqrt(sum(metrics[name]["actual_norm"] ** 2 for name in present))
    if reference == 0.0 and actual == 0.0:
        cosine = 1.0
    elif reference == 0.0 or actual == 0.0:
        cosine = 0.0
    else:
        cosine = dots / (actual * reference)
    cosine = max(-1.0, min(1.0, cosine))
    return {
        "relative_l2": error / max(reference, 1e-12),
        "cosine": cosine,
        "error_norm": error,
        "reference_norm": reference,
    }


def compare_update(
    model: CortexLM,
    tokens: torch.Tensor,
    mask: torch.Tensor | None = None,
    weights: torch.Tensor | None = None,
    targets: torch.Tensor | None = None,
    normalize: bool = True,
) -> dict[str, Any]:
    """Compare the local contrastive update with the exact batch descent.

    ``current`` and ``reference`` contain the actual update dictionaries for
    further inspection.  ``metrics`` contains JSON-serializable scalar
    diagnostics; no autograd graph is retained after this function returns.
    """
    current = compute_update(
        model, tokens, mask=mask, weights=weights, targets=targets,
        normalize=normalize,
    )
    reference = autograd_update(
        model, tokens, mask=mask, weights=weights, targets=targets,
        normalize=normalize,
    )
    metrics = {
        name: _one_metric(current.deltas[name], reference["deltas"][name])
        for name in current.deltas
    }
    contrastive_names = ["E", "Q", "P", "b", "W"]
    readout_names = ["O", "output_bias"]
    return {
        "current": current,
        "reference": reference,
        "metrics": metrics,
        "aggregate": {
            "all": _aggregate(metrics, list(metrics)),
            "contrastive": _aggregate(metrics, contrastive_names),
            "readout": _aggregate(metrics, readout_names),
        },
        "current_stats": current.stats,
        "reference_loss": reference["loss"],
    }


def _json_result(result: dict[str, Any]) -> dict[str, Any]:
    """Strip tensors and update objects from a comparison for JSON output."""
    return {
        "current_stats": result["current_stats"],
        "reference_loss": result["reference_loss"],
        "aggregate": result["aggregate"],
        "parameters": result["metrics"],
    }


def main(argv: list[str] | None = None) -> None:
    """Audit one packed batch from a checkpoint (research utility)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", required=True, help="TinyBrain JSONL path")
    parser.add_argument("--cache-dir", default=".arc_cache")
    parser.add_argument("--output", help="optional JSON output path")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seq-len", type=int, default=33)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--beta", type=float)
    parser.add_argument("--free-sweeps", type=int)
    parser.add_argument("--nudge-sweeps", type=int)
    parser.add_argument("--record-indices", help="comma-separated record indices; default: dispersed sample")
    args = parser.parse_args(argv)

    # Imported lazily to keep the numerical reference usable on its own.
    from .train import load_checkpoint, resolve_dataset

    model, _ = load_checkpoint(args.checkpoint, args.device)
    if args.beta is not None:
        model.cfg.beta = args.beta
    if args.free_sweeps is not None:
        model.cfg.free_sweeps = args.free_sweeps
    if args.nudge_sweeps is not None:
        model.cfg.nudge_sweeps = args.nudge_sweeps
    data_path, _, _ = resolve_dataset(args.data)
    index = JsonlIndex.build(data_path, cache_dir=args.cache_dir)
    if args.record_indices:
        indices = [int(x) for x in args.record_indices.split(",")]
    else:
        # Fixed dispersed records avoid the source/category ordering bias.
        indices = [0, 100, 1000, 100000, 1000000, index.records - 1]
    indices = [i for i in indices if 0 <= i < index.records]
    if not indices:
        raise ValueError("record-indices did not select any valid records")
    stream = PackedBatchStream(
        index, ByteTokenizer(), batch_size=args.batch_size, seq_len=args.seq_len,
        seed=args.seed, shuffle=True, indices=torch.tensor(indices, dtype=torch.long).numpy(),
    )
    tokens = torch.from_numpy(stream.next_batch()).long().to(args.device)
    result = compare_update(model, tokens)
    payload = _json_result(result)
    payload.update({
        "checkpoint": args.checkpoint,
        "tokens": list(tokens.shape),
        "beta": model.cfg.beta,
        "free_sweeps": model.cfg.free_sweeps,
        "nudge_sweeps": model.cfg.nudge_sweeps,
    })
    text = json.dumps(payload, indent=2, sort_keys=True)
    print(text)
    if args.output:
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    index.close()


if __name__ == "__main__":
    main()
