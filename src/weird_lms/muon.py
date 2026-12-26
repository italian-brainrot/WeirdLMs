"""Single-device Muon and hybrid Muon/AdamW optimizers.

Muon (MomentUm Orthogonalized by Newton--Schulz) applies SGD momentum to a
matrix gradient and then replaces the update direction with an approximately
orthogonal matrix.  The quintic Newton--Schulz iteration used here follows
Keller Jordan's reference implementation:
https://github.com/KellerJordan/Muon

This project uses the single-device variant.  Hidden matrix weights use Muon;
embeddings, output heads, norms, and biases use AdamW through
:class:`MuonWithAuxAdam`.  Keeping the two update rules in one optimizer makes
checkpointing and learning-rate scheduling explicit without distributed
communication or external dependencies.
"""
from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Optional

import torch
from torch import nn


def zeropower_via_newtonschulz5(
    grad: torch.Tensor, steps: int = 5
) -> torch.Tensor:
    """Approximately orthogonalize a matrix with a quintic NS iteration.

    The iteration is run in bfloat16 on CUDA floating-point tensors for speed,
    and in the input dtype on CPU (with low-precision inputs promoted to
    float32).  The result is converted back to ``grad.dtype``.  As in the
    reference Muon implementation, this is an approximate orthogonalization,
    not an explicit SVD.
    """
    if grad.ndim != 2:
        raise ValueError("Newton--Schulz orthogonalization expects a 2D matrix")
    if steps < 1:
        raise ValueError("steps must be positive")
    if not grad.is_floating_point():
        raise TypeError("grad must be floating point")

    if grad.is_cuda and grad.dtype in (
        torch.float16, torch.bfloat16, torch.float32
    ):
        dtype = torch.bfloat16
    elif grad.dtype in (torch.float16, torch.bfloat16):
        dtype = torch.float32
    else:
        dtype = grad.dtype
    x = grad.to(dtype)
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.mT

    # Bound the spectral norm before the fixed-coefficient iteration.  The
    # coefficients (3.4445, -4.7750, 2.0315) are the standard Muon quintic.
    a, b, c = 3.4445, -4.7750, 2.0315
    x = x / (x.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        gram = x @ x.mT
        correction = b * gram + c * (gram @ gram)
        x = a * x + correction @ x
    if transposed:
        x = x.mT
    return x.to(grad.dtype)


def muon_update(
    grad: torch.Tensor,
    momentum_buffer: torch.Tensor,
    *,
    beta: float = 0.95,
    ns_steps: int = 5,
    nesterov: bool = True,
) -> torch.Tensor:
    """Update ``momentum_buffer`` in place and compute one Muon update.

    ``grad`` is left unchanged.  ``grad`` and ``momentum_buffer`` have the
    parameter shape.  Convolution and other higher-rank weights are flattened
    to ``(out_features, -1)`` for the
    orthogonalization and then restored to their original shape.
    """
    if grad.shape != momentum_buffer.shape:
        raise ValueError("grad and momentum_buffer must have the same shape")
    if grad.ndim < 2:
        raise ValueError("Muon updates require a parameter with at least 2 dimensions")
    if not 0.0 <= beta < 1.0:
        raise ValueError("beta must be in [0, 1)")

    momentum_buffer.lerp_(grad, 1.0 - beta)
    if nesterov:
        # Tensor.lerp (rather than grad.lerp_) deliberately leaves p.grad
        # untouched; callers can inspect or reuse their gradients afterwards.
        update = grad.lerp(momentum_buffer, beta)
    else:
        update = momentum_buffer
    matrix = update if update.ndim == 2 else update.reshape(update.shape[0], -1)
    orthogonal = zeropower_via_newtonschulz5(matrix, steps=ns_steps)
    # Match the reference's shape-aware spectral-norm scaling.  In particular,
    # tall matrices receive a larger update than wide matrices.
    scale = max(1.0, matrix.shape[0] / matrix.shape[1]) ** 0.5
    return (orthogonal * scale).reshape(grad.shape)


class Muon(torch.optim.Optimizer):
    """Single-device Muon optimizer for matrix (or flattened conv) weights.

    Use :func:`make_muon_optimizer` for a complete language-model parameter
    set; this class is useful when all supplied parameters should use Muon.
    Parameters with gradients set to ``None`` are skipped.
    """

    def __init__(
        self,
        params: Iterable[nn.Parameter],
        lr: float = 0.02,
        weight_decay: float = 0.0,
        momentum: float = 0.95,
        ns_steps: int = 5,
        nesterov: bool = True,
    ):
        if lr < 0 or weight_decay < 0:
            raise ValueError("lr and weight_decay must be non-negative")
        if not 0.0 <= momentum < 1.0:
            raise ValueError("momentum must be in [0, 1)")
        if ns_steps < 1:
            raise ValueError("ns_steps must be positive")
        super().__init__(params, dict(
            lr=lr,
            weight_decay=weight_decay,
            momentum=momentum,
            ns_steps=ns_steps,
            nesterov=nesterov,
        ))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            for parameter in group["params"]:
                if parameter.grad is None:
                    continue
                if parameter.grad.is_sparse:
                    raise RuntimeError("Muon does not support sparse gradients")
                if parameter.ndim < 2:
                    raise ValueError("Muon received a scalar/1D parameter; use AdamW for it")
                state = self.state[parameter]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(parameter)
                update = muon_update(
                    parameter.grad,
                    state["momentum_buffer"],
                    beta=group["momentum"],
                    ns_steps=group["ns_steps"],
                    nesterov=group["nesterov"],
                )
                parameter.mul_(1.0 - group["lr"] * group["weight_decay"])
                parameter.add_(update, alpha=-group["lr"])
        return loss


class MuonWithAuxAdam(torch.optim.Optimizer):
    """Hybrid single-device optimizer with explicit ``use_muon`` groups.

    Each parameter group is a dictionary with ``params`` and ``use_muon``.
    Muon groups use ``lr``, ``momentum``, ``weight_decay``, ``ns_steps``, and
    ``nesterov``.  Adam groups use the usual AdamW ``lr``, ``betas``, ``eps``,
    and ``weight_decay`` entries.  The constructor supplies defaults for any
    omitted entries; :func:`make_muon_optimizer` builds the usual two groups
    for a transformer or Ratchet-LM.
    """

    def __init__(
        self,
        param_groups: Iterable[dict | Iterable[nn.Parameter]],
        *,
        lr: float = 0.02,
        adam_lr: float = 3e-4,
        weight_decay: float = 0.0,
        adam_weight_decay: Optional[float] = None,
        momentum: float = 0.95,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        ns_steps: int = 5,
        nesterov: bool = True,
    ):
        if lr < 0 or adam_lr < 0:
            raise ValueError("learning rates must be non-negative")
        if weight_decay < 0 or (adam_weight_decay is not None and adam_weight_decay < 0):
            raise ValueError("weight decay must be non-negative")
        if not 0.0 <= momentum < 1.0:
            raise ValueError("momentum must be in [0, 1)")
        if not 0.0 <= betas[0] < 1.0 or not 0.0 <= betas[1] < 1.0:
            raise ValueError("Adam beta values must be in [0, 1)")
        if eps <= 0 or ns_steps < 1:
            raise ValueError("eps and ns_steps must be positive")

        normalized = []
        for group in param_groups:
            if isinstance(group, dict):
                values = group.copy()
                params = list(values.pop("params"))
            else:
                params = list(group)
                values = {}
            use_muon = values.pop("use_muon", None)
            if use_muon is None:
                # This fallback is convenient for a matrix-only list.  The
                # model builder always specifies the flag explicitly.
                use_muon = bool(params) and all(p.ndim >= 2 for p in params)
            values["use_muon"] = bool(use_muon)
            if use_muon:
                values.setdefault("lr", lr)
                values.setdefault("weight_decay", weight_decay)
            else:
                values.setdefault("lr", adam_lr)
                values.setdefault(
                    "weight_decay",
                    weight_decay if adam_weight_decay is None else adam_weight_decay,
                )
            normalized.append({"params": params, **values})

        super().__init__(normalized, dict(
            lr=lr,
            weight_decay=weight_decay,
            momentum=momentum,
            betas=betas,
            eps=eps,
            ns_steps=ns_steps,
            nesterov=nesterov,
            use_muon=True,
        ))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            if group["use_muon"]:
                self._step_muon(group)
            else:
                self._step_adamw(group)
        return loss

    def _step_muon(self, group: dict) -> None:
        for parameter in group["params"]:
            if parameter.grad is None:
                continue
            if parameter.grad.is_sparse:
                raise RuntimeError("Muon does not support sparse gradients")
            if parameter.ndim < 2:
                raise ValueError("Muon received a scalar/1D parameter; use AdamW for it")
            state = self.state[parameter]
            if "momentum_buffer" not in state:
                state["momentum_buffer"] = torch.zeros_like(parameter)
            update = muon_update(
                parameter.grad,
                state["momentum_buffer"],
                beta=group["momentum"],
                ns_steps=group["ns_steps"],
                nesterov=group["nesterov"],
            )
            parameter.mul_(1.0 - group["lr"] * group["weight_decay"])
            parameter.add_(update, alpha=-group["lr"])

    def _step_adamw(self, group: dict) -> None:
        beta1, beta2 = group["betas"]
        for parameter in group["params"]:
            if parameter.grad is None:
                continue
            if parameter.grad.is_sparse:
                raise RuntimeError("AdamW does not support sparse gradients")
            state = self.state[parameter]
            if "step" not in state:
                state["step"] = 0
            if "exp_avg" not in state:
                state["exp_avg"] = torch.zeros_like(parameter)
            if "exp_avg_sq" not in state:
                state["exp_avg_sq"] = torch.zeros_like(parameter)
            # Store a Python integer so checkpoints are portable across devices
            # and do not require a CUDA synchronization on every update.
            previous_step = state["step"]
            if torch.is_tensor(previous_step):
                previous_step = int(previous_step.item())
            step = int(previous_step) + 1
            state["step"] = step

            grad = parameter.grad
            exp_avg = state["exp_avg"]
            exp_avg_sq = state["exp_avg_sq"]
            exp_avg.lerp_(grad, 1.0 - beta1)
            exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
            bias_correction1 = 1.0 - beta1**step
            bias_correction2 = 1.0 - beta2**step
            parameter.mul_(1.0 - group["lr"] * group["weight_decay"])
            denominator = (exp_avg_sq.sqrt() / math.sqrt(bias_correction2)).add_(
                group["eps"]
            )
            parameter.addcdiv_(
                exp_avg, denominator, value=-group["lr"] / bias_correction1
            )


def partition_parameters(
    model: nn.Module,
) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    """Split model parameters into hidden Muon matrices and AdamW auxiliaries.

    Embedding weights and modules named ``head`` are kept in AdamW, following
    the reference recommendation for input/output layers.  All other
    floating-point parameters with at least two dimensions use Muon; scalar
    and vector parameters use AdamW.  Duplicate tied parameters are returned
    only once by ``model.parameters()``.
    """
    embedding_weights = {
        id(module.weight)
        for module in model.modules()
        if isinstance(module, nn.Embedding)
    }
    head_weights = {
        id(module.weight)
        for name, module in model.named_modules()
        if (name == "head" or name.endswith(".head")) and isinstance(module, nn.Linear)
    }
    muon_params: list[nn.Parameter] = []
    adam_params: list[nn.Parameter] = []
    for parameter in model.parameters():
        if not parameter.requires_grad:
            continue
        if (
            parameter.ndim < 2
            or id(parameter) in embedding_weights
            or id(parameter) in head_weights
        ):
            adam_params.append(parameter)
        else:
            muon_params.append(parameter)
    return muon_params, adam_params


def make_muon_optimizer(
    model: nn.Module,
    *,
    muon_lr: float = 0.02,
    adam_lr: float = 3e-4,
    muon_weight_decay: float = 0.0,
    adam_weight_decay: float = 0.1,
    momentum: float = 0.95,
    betas: tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-8,
    ns_steps: int = 5,
    nesterov: bool = True,
) -> MuonWithAuxAdam:
    """Build the standard hidden-matrix Muon plus auxiliary AdamW optimizer."""
    muon_params, adam_params = partition_parameters(model)
    groups = []
    if muon_params:
        groups.append({"params": muon_params, "use_muon": True})
    if adam_params:
        groups.append({"params": adam_params, "use_muon": False})
    return MuonWithAuxAdam(
        groups,
        lr=muon_lr,
        adam_lr=adam_lr,
        weight_decay=muon_weight_decay,
        adam_weight_decay=adam_weight_decay,
        momentum=momentum,
        betas=betas,
        eps=eps,
        ns_steps=ns_steps,
        nesterov=nesterov,
    )


__all__ = [
    "Muon",
    "MuonWithAuxAdam",
    "make_muon_optimizer",
    "muon_update",
    "partition_parameters",
    "zeropower_via_newtonschulz5",
]
