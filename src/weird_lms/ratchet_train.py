"""Train Ratchet-LM on the cached TinyBrain byte stream.

This is a thin architecture-specific front end for the same resumable trainer
used by the transformer baseline.  The data split, packed batches, evaluation,
learning-rate schedule, and checkpoint contents are therefore directly
comparable.  Example::

    PYTHONPATH=src python -m weird_lms.ratchet_train \
      --output-dir runs/ratchet/tinybrain --steps 50000 \
      --batch-size 8 --seq-len 256 --device cuda

``--steps`` is the total target step when resuming.  Add ``--optimizer muon``
to use hidden-matrix Muon updates with AdamW for embeddings, the output head,
and scalar/vector parameters; the default remains AdamW.
"""
from __future__ import annotations

import argparse

from .transformer_train import (
    build_parser as _build_transformer_parser,
    evaluate,
    generate,
    train as _train_shared,
)


def build_parser() -> argparse.ArgumentParser:
    parser = _build_transformer_parser()
    parser.description = __doc__
    parser.set_defaults(output_dir="runs/ratchet/tinybrain")
    group = parser.add_argument_group("Ratchet-LM architecture")
    group.add_argument("--d-head", type=int, default=None)
    group.add_argument("--d-value", type=int, default=None)
    group.add_argument("--chunk-size", type=int, default=None)
    group.add_argument("--n-banks", type=int, default=None)
    group.add_argument(
        "--bank-rho-min", type=float, nargs="+", default=None,
        help="positive per-bank decay floors, e.g. --bank-rho-min .95 .90",
    )
    group.add_argument("--lam", type=float, default=None, help="core prior precision")
    group.add_argument("--jitter", type=float, default=None, help="Cholesky jitter")
    group.add_argument(
        "--attn-every", type=int, default=None,
        help="insert causal attention every N layers; 0 disables attention",
    )
    group.add_argument(
        "--tie-embeddings", dest="tie_embeddings",
        action=argparse.BooleanOptionalAction, default=None,
    )
    group.add_argument(
        "--uncertainty-gate", dest="use_uncertainty_gate",
        action=argparse.BooleanOptionalAction, default=None,
    )
    group.add_argument(
        "--bocpd-regimes", type=int, default=None,
        help="number R of BOCPD run-length hypotheses; 0 disables the mixture",
    )
    group.add_argument(
        "--bocpd-chunk-size", type=int, default=None,
        help="BOCPD transition chunk size; 1 gives token-level BOCPD",
    )
    group.add_argument(
        "--bocpd-hazard", type=float, default=None,
        help="change probability per BOCPD chunk (the largest run is forced to change)",
    )
    group.add_argument(
        "--bocpd-noise-var", type=float, default=None,
        help="observation variance used by the BOCPD predictive likelihood",
    )
    group.add_argument(
        "--bocpd-detach-weights", dest="bocpd_detach_weights",
        action=argparse.BooleanOptionalAction, default=None,
        help="detach the discrete posterior update (default: enabled)",
    )
    group.add_argument(
        "--bohning-output", "--bohning-output-posterior", dest="bohning_output",
        action=argparse.BooleanOptionalAction, default=None,
        help="use the full Böhning multinomial output-head posterior",
    )
    group.add_argument(
        "--bohning-carry-state", dest="bohning_carry_state",
        action=argparse.BooleanOptionalAction, default=None,
        help="carry the output posterior across training batches (default: enabled)",
    )
    group.add_argument("--bohning-prior-precision", type=float, default=None)
    group.add_argument(
        "--bohning-curvature", type=float, default=None,
        help="Böhning quadratic-bound curvature (default and minimum: 0.5)",
    )
    group.add_argument(
        "--bohning-decay", type=float, default=None,
        help="decay per target in reset mode, or per training batch in persistent mode (default: 1)",
    )
    group.add_argument(
        "--bohning-chunk-size", type=int, default=None,
        help="output posterior Cholesky chunk size; 1 is exact streaming",
    )
    group.add_argument(
        "--bohning-update-chunk-size", type=int, default=None,
        help="observations per sequential persistent-posterior update; None uses the whole batch",
    )
    group.add_argument(
        "--bohning-passes", type=int, default=None,
        help="causal fixed-point passes per output chunk (default: 2)",
    )
    group.add_argument(
        "--bohning-detach-chunks", dest="bohning_detach_chunks",
        action=argparse.BooleanOptionalAction, default=None,
        help="truncate output-state gradients at chunk boundaries (default: enabled)",
    )
    group.add_argument("--rope-theta", type=float, default=None)
    group.add_argument(
        "--resid-scale", action=argparse.BooleanOptionalAction, default=None,
    )
    return parser


def train(args: argparse.Namespace) -> dict:
    return _train_shared(args, model_kind="ratchet")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    train(args)
    return 0


__all__ = ["build_parser", "evaluate", "generate", "train", "main"]


if __name__ == "__main__":
    raise SystemExit(main())
