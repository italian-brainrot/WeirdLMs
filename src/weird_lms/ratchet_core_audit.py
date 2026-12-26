"""Numerical audit of Ratchet's chunked core against literal streaming RLS.

Run with the project on ``PYTHONPATH``::

    python -m weird_lms.ratchet_core_audit --output runs/ratchet/tinybrain/core_audit.json

The audit uses float64 and checks predictions, predictive variances, carried
precision/natural-mean state, and the sequential log-determinant information
identity ``0.5 * sum(log1p(variance / rho))``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .ratchet import conjugate_core_chunked, conjugate_core_step


@torch.no_grad()
def _reference(phi, val, rho, P, b):
    outputs, variances = [], []
    for t in range(phi.shape[2]):
        out, var, P, b = conjugate_core_step(
            phi[:, :, t], val[:, :, t], rho[:, :, t], P, b, jitter=1e-12
        )
        outputs.append(out)
        variances.append(var)
    return (
        torch.stack(outputs, dim=2), torch.stack(variances, dim=2), P, b,
    )


def _max_error(actual, expected) -> float:
    return float((actual - expected).abs().max().item())


def audit(device: str = "cpu", seed: int = 1234) -> dict:
    torch.manual_seed(seed)
    device = torch.device(device)
    B, H, T, d, dv = 2, 2, 17, 4, 3
    phi = torch.randn(B, H, T, d, dtype=torch.float64, device=device)
    val = torch.randn(B, H, T, dv, dtype=torch.float64, device=device)
    A = torch.randn(B, H, d, d, dtype=torch.float64, device=device) * 0.2
    P0 = A @ A.transpose(-1, -2) + 1.3 * torch.eye(d, dtype=torch.float64, device=device)
    b0 = torch.randn(B, H, d, dv, dtype=torch.float64, device=device)
    cases = []
    for gated in (False, True):
        rho = (
            torch.rand(B, H, T, dtype=torch.float64, device=device) * 0.35 + 0.65
            if gated else torch.ones(B, H, T, dtype=torch.float64, device=device)
        )
        expected_out, expected_var, expected_P, expected_b = _reference(
            phi, val, rho, P0.clone(), b0.clone()
        )
        sequential_info = 0.5 * torch.log1p(expected_var / rho).sum(-1)
        for chunk_size in (1, 4, 8, 32):
            out, var, info, P, b = conjugate_core_chunked(
                phi, val, rho, P0.clone(), b0.clone(), chunk_size,
                jitter=1e-12, return_var=True, return_info=True,
            )
            case = {
                "gated": gated,
                "chunk_size": chunk_size,
                "prediction_max_abs_error": _max_error(out, expected_out),
                "variance_max_abs_error": _max_error(var, expected_var),
                "precision_max_abs_error": _max_error(P, expected_P),
                "natural_mean_max_abs_error": _max_error(b, expected_b),
                "information_max_abs_error": _max_error(info, sequential_info),
            }
            cases.append(case)
    return {
        "dtype": "float64",
        "device": str(device),
        "seed": seed,
        "shape": {"batch": B, "heads": H, "tokens": T, "features": d, "values": dv},
        "cases": cases,
        "max_errors": {
            key: max(case[key] for case in cases)
            for key in (
                "prediction_max_abs_error", "variance_max_abs_error",
                "precision_max_abs_error", "natural_mean_max_abs_error",
                "information_max_abs_error",
            )
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--output")
    args = parser.parse_args(argv)
    result = audit(args.device, args.seed)
    text = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    print(json.dumps(result["max_errors"], sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
