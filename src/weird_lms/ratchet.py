"""Ratchet-LM: a transformer trunk with exact finite-state linear cores.

The central update is Bayesian linear regression with optional precision
forgetting.  For a feature ``phi_t``, target ``v_t`` and decay ``rho_t``::

    prediction = phi_t @ inv(P) @ b       # before observing token t
    P <- rho_t * P + phi_t phi_t^T
    b <- rho_t * b + phi_t v_t^T

The chunked implementation below is an exact algebraic rearrangement of that
recurrence (up to the small Cholesky jitter), not a delta-rule approximation.
It returns causal predictions, predictive variances, and the carried state.
All core arithmetic is float32 (or float64 when requested by the input), even
when the surrounding network runs under autocast.

This module implements exact cores, residual timescale banks, uncertainty,
optional chunked BOCPD run-length mixtures, and a hybrid attention trunk.
An opt-in full Böhning multinomial output posterior is implemented in
``bohning.py``; the default output head remains ordinary cross-entropy.
Muon optimization is provided by ``muon.py`` and can be selected by the shared
trainer without changing this model's forward pass.
"""
from __future__ import annotations

import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
@dataclass
class RatchetConfig:
    # These names deliberately match TransformerConfig so the shared TinyBrain
    # data stream, evaluation, and generation code can be reused.
    vocab_size: int = 257  # UTF-8 bytes 0..255 plus EOS 256
    d_model: int = 192
    n_layers: int = 4
    n_heads: int = 4
    d_ff: int = 768
    max_seq_len: int = 256
    dropout: float = 0.0

    # Ratchet core shape.  None means one core feature per attention head.
    d_head: Optional[int] = None
    d_value: Optional[int] = None
    chunk_size: int = 32
    n_banks: int = 1
    # A positive floor is important: whitening by cumulative decay is
    # numerically meaningless at exactly zero.  The memory layer adaptively
    # shortens chunks for very small positive floors.
    bank_rho_min: tuple[float, ...] = (0.95, 0.90)
    lam: float = 1.0
    jitter: float = 1e-4
    attn_every: int = 4  # 0 = pure linear trunk
    tie_embeddings: bool = False
    use_uncertainty_gate: bool = False

    # Chunked BOCPD over R run-length hypotheses.  Zero disables the mixture
    # and preserves the original single-core memory path.  Each hypothesis has
    # its own fresh-prior (P, b) state; the posterior is updated from the
    # prequential Gaussian predictive likelihood of the observed core targets.
    bocpd_regimes: int = 0
    # BOCPD transitions happen at these chunk boundaries.  None uses
    # chunk_size; setting 1 gives token-level BOCPD (at a higher cost).
    bocpd_chunk_size: Optional[int] = None
    bocpd_hazard: float = 0.01  # probability of a change per BOCPD chunk
    bocpd_noise_var: float = 1.0  # observation variance in core-target units
    bocpd_detach_weights: bool = True

    # Full Böhning multinomial output-head posterior.  Disabled by default so
    # existing checkpoints and the ordinary cross-entropy path are unchanged.
    # In the default persistent mode, the output posterior is carried across
    # training batches and is not updated during evaluation.  The alternative
    # resets it for each input sequence, like the memory cores.
    bohning_output: bool = False
    bohning_carry_state: bool = True
    bohning_prior_precision: float = 1.0
    # Böhning's multinomial bound has curvature 1/2.  Larger values give a
    # more conservative (looser) quadratic bound; smaller values are invalid.
    bohning_curvature: float = 0.5
    # Per target in reset mode; once per training batch in persistent mode.
    bohning_decay: float = 1.0
    bohning_chunk_size: int | None = None  # None uses chunk_size
    # Persistent mode can accumulate several smaller updates per training batch.
    bohning_update_chunk_size: int | None = None
    bohning_passes: int = 2  # causal fixed-point passes per output chunk
    bohning_detach_chunks: bool = True  # truncate state gradients at chunks

    rope_theta: float = 10000.0
    resid_scale: bool = True

    def __post_init__(self) -> None:
        for name in (
            "vocab_size", "d_model", "n_layers", "n_heads", "d_ff",
            "max_seq_len", "chunk_size", "n_banks",
        ):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        if self.d_head is None:
            self.d_head = self.d_model // self.n_heads
        if self.d_value is None:
            self.d_value = self.d_head
        if self.d_head < 1 or self.d_value < 1:
            raise ValueError("d_head and d_value must be positive")
        if self.d_model // self.n_heads % 2:
            raise ValueError("attention head dimension must be even for RoPE")
        if self.d_head % 2:
            raise ValueError("d_head must be even when RoPE is applied to core keys")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if self.attn_every < 0:
            raise ValueError("attn_every must be non-negative")
        if self.lam <= 0 or self.jitter <= 0 or self.rope_theta <= 0:
            raise ValueError("lam, jitter, and rope_theta must be positive")
        if not self.bank_rho_min:
            raise ValueError("bank_rho_min must contain at least one decay floor")
        for floor in self.bank_rho_min:
            if not 0.0 < floor <= 1.0:
                raise ValueError("bank decay floors must be in (0, 1]")
        if self.bocpd_regimes < 0:
            raise ValueError("bocpd_regimes must be non-negative")
        if self.bocpd_chunk_size is not None and self.bocpd_chunk_size < 1:
            raise ValueError("bocpd_chunk_size must be positive when set")
        if not 0.0 <= self.bocpd_hazard <= 1.0:
            raise ValueError("bocpd_hazard must be in [0, 1]")
        if self.bocpd_noise_var <= 0:
            raise ValueError("bocpd_noise_var must be positive")
        if self.bohning_prior_precision <= 0:
            raise ValueError("bohning_prior_precision must be positive")
        if self.bohning_curvature < 0.5:
            raise ValueError("bohning_curvature must be at least 0.5")
        if not 0.0 < self.bohning_decay <= 1.0:
            raise ValueError("bohning_decay must be in (0, 1]")
        if self.bohning_chunk_size is not None and self.bohning_chunk_size < 1:
            raise ValueError("bohning_chunk_size must be positive when set")
        if self.bohning_update_chunk_size is not None and self.bohning_update_chunk_size < 1:
            raise ValueError("bohning_update_chunk_size must be positive when set")
        if self.bohning_passes < 1:
            raise ValueError("bohning_passes must be positive")
        if self.bohning_output and self.tie_embeddings:
            raise ValueError("Böhning output posterior cannot tie the output head to embeddings")


# ---------------------------------------------------------------------------
# Norms and rotary embeddings
# ---------------------------------------------------------------------------
class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x * self.weight.float()).to(dtype)


class RotaryEmbedding(nn.Module):
    def __init__(self, dim: int, max_seq: int, theta: float = 10000.0):
        super().__init__()
        if dim % 2:
            raise ValueError("RoPE dimension must be even")
        inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim))
        freqs = torch.outer(torch.arange(max_seq).float(), inv_freq)
        self.register_buffer("cos", freqs.cos(), persistent=False)
        self.register_buffer("sin", freqs.sin(), persistent=False)

    def forward(self, seq_len: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        return self.cos[:seq_len].to(device), self.sin[:seq_len].to(device)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply split-half RoPE to ``(batch, heads, time, dim)`` tensors."""
    cos = torch.cat((cos, cos), dim=-1)[None, None, :, :]
    sin = torch.cat((sin, sin), dim=-1)[None, None, :, :]
    return q * cos + _rotate_half(q) * sin, k * cos + _rotate_half(k) * sin


# ---------------------------------------------------------------------------
# Exact conjugate core
# ---------------------------------------------------------------------------
def _core_dtype(*tensors: torch.Tensor) -> torch.dtype:
    # Preserve float64 for reference tests and high-precision experiments;
    # never run Cholesky in bf16/fp16.
    return torch.float64 if any(t.dtype == torch.float64 for t in tensors) else torch.float32


def _spd_inverse(P: torch.Tensor, jitter: float) -> torch.Tensor:
    """Invert a symmetric positive-definite precision without explicit inv()."""
    eye = torch.eye(P.shape[-1], device=P.device, dtype=P.dtype).expand_as(P)
    P = 0.5 * (P + P.transpose(-1, -2))
    try:
        L = torch.linalg.cholesky(P)
    except RuntimeError:
        # This is only a numerical fallback.  Valid Ratchet configurations
        # stay SPD by construction; the retry helps float32 long streams.
        L = torch.linalg.cholesky(P + (10.0 * jitter) * eye)
    return torch.cholesky_solve(eye, L)


def _cholesky_spd(matrix: torch.Tensor, jitter: float) -> torch.Tensor:
    eye = torch.eye(matrix.shape[-1], device=matrix.device, dtype=matrix.dtype)
    matrix = 0.5 * (matrix + matrix.transpose(-1, -2))
    try:
        return torch.linalg.cholesky(matrix + jitter * eye)
    except RuntimeError:
        return torch.linalg.cholesky(matrix + (100.0 * jitter) * eye)


def conjugate_core_chunked(
    phi: torch.Tensor,
    val: torch.Tensor,
    rho: torch.Tensor,
    P: torch.Tensor,
    b: torch.Tensor,
    chunk_size: int,
    jitter: float = 1e-4,
    return_var: bool = False,
    return_info: bool = False,
    validate: bool = True,
):
    """Evaluate the exact gated RLS recurrence in causal Cholesky chunks.

    Shapes are ``phi=(B,H,T,d)``, ``val=(B,H,T,dv)``, ``rho=(B,H,T)``,
    ``P=(B,H,d,d)`` and ``b=(B,H,d,dv)``.  ``P`` and ``b`` are the state
    *before* the first token.  The returned state is after the last token.

    The decay convention is important.  Within a chunk, with
    ``g_t=prod_{u<=t} rho_u``, ``psi_t=phi_t/sqrt(g_t)`` and
    ``vtilde_t=v_t/sqrt(g_t)``, the carried state is
    ``P <- g_C (P + Psi^T Psi)`` and
    ``b <- g_C (b + Psi^T Vtilde)``.  The raw (not whitened) query is used in
    the prediction Gram matrix; this is what makes the gated predictions match
    the literal recurrence.

    Return conventions are kept compatible with the proposal:
    ``(out, P, b)`` normally, ``(out, var, P, b)`` with ``return_var=True``.
    If ``return_info=True``, the log-determinant information is inserted
    before the state: ``(out, info, P, b)`` or ``(out, var, info, P, b)``.
    Information is ``0.5 logdet(I + Psi P^-1 Psi^T)`` summed over chunks.
    """
    if phi.ndim != 4 or val.ndim != 4 or rho.ndim != 3:
        raise ValueError("phi/val must be (B,H,T,d)/(B,H,T,dv), rho must be (B,H,T)")
    B, H, T, d = phi.shape
    if val.shape[:3] != (B, H, T) or rho.shape != (B, H, T):
        raise ValueError("phi, val, and rho batch/head/time shapes differ")
    dv = val.shape[-1]
    if P.shape != (B, H, d, d) or b.shape != (B, H, d, dv):
        raise ValueError("P or b has an incompatible shape")
    if T == 0:
        out = phi.new_empty((B, H, 0, dv), dtype=_core_dtype(phi, val))
        if return_var:
            var = phi.new_empty((B, H, 0), dtype=out.dtype)
        info = phi.new_zeros((B, H), dtype=out.dtype)
        if return_var and return_info:
            return out, var, info, P, b
        if return_var:
            return out, var, P, b
        if return_info:
            return out, info, P, b
        return out, P, b
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    if jitter <= 0:
        raise ValueError("jitter must be positive")

    dtype = _core_dtype(phi, val, rho, P, b)
    phi, val, rho, P, b = (t.to(dtype) for t in (phi, val, rho, P, b))
    if validate:
        if not bool(torch.isfinite(rho).all()):
            raise ValueError("rho must contain only finite values")
        # A zero decay makes the precision singular after a rank-one update.  The
        # exact whitened-Cholesky representation requires a positive decay; the
        # model enforces this in its configuration and here for direct callers.
        if bool((rho <= 0).any()) or bool((rho > 1).any()):
            raise ValueError("rho values must be in (0, 1] for the exact chunk kernel")

    dev = phi.device
    outs: list[torch.Tensor] = []
    vars_: list[torch.Tensor] = []
    infos: list[torch.Tensor] = []
    for start in range(0, T, chunk_size):
        end = min(start + chunk_size, T)
        C = end - start
        p = phi[:, :, start:end]  # raw queries, (B,H,C,d)
        v = val[:, :, start:end]
        r = rho[:, :, start:end]

        g = torch.cumprod(r, dim=-1)
        gm = torch.cat((torch.ones_like(g[..., :1]), g[..., :-1]), dim=-1)
        sg = g.sqrt().unsqueeze(-1)
        psi = p / sg
        vt = v / sg
        Pinv = _spd_inverse(P, jitter)
        psiP = psi @ Pinv
        K = psiP @ psi.transpose(-1, -2)
        eye = torch.eye(C, device=dev, dtype=dtype)
        L = _cholesky_spd(K + eye, jitter)

        rhs = vt - psiP @ b
        z = torch.linalg.solve_triangular(L, rhs, upper=False)
        V = (p @ Pinv) @ psi.transpose(-1, -2)
        # V L^{-T}, followed by the strictly-lower causal mask.  The mask is
        # applied after the triangular solve, not before it.
        Tm = torch.linalg.solve_triangular(
            L, V.transpose(-1, -2), upper=False
        ).transpose(-1, -2)
        causal = torch.tril(torch.ones(C, C, device=dev, dtype=dtype), diagonal=-1)
        pred = (p @ Pinv) @ b + (Tm * causal) @ z
        outs.append(pred)

        if return_var:
            # Predictive variance before observing each token.  The upper
            # triangle removes current/future observations from the full
            # Cholesky solve; gm restores the decayed prior scale.
            Z = torch.linalg.solve_triangular(L, psiP @ p.transpose(-1, -2), upper=False)
            base = ((p @ Pinv) * p).sum(-1)
            var = (base - (torch.triu(Z, diagonal=1) ** 2).sum(-2)) / gm
            vars_.append(var.clamp_min(0.0))
        if return_info:
            infos.append(torch.log(torch.diagonal(L, dim1=-2, dim2=-1)).sum(-1))

        gC = g[..., -1].unsqueeze(-1).unsqueeze(-1)
        P = gC * (P + psi.transpose(-1, -2) @ psi)
        b = gC * (b + psi.transpose(-1, -2) @ vt)

    out = torch.cat(outs, dim=2)
    if return_var and return_info:
        return out, torch.cat(vars_, dim=2), torch.stack(infos, dim=-1).sum(-1), P, b
    if return_var:
        return out, torch.cat(vars_, dim=2), P, b
    if return_info:
        return out, torch.stack(infos, dim=-1).sum(-1), P, b
    return out, P, b


def conjugate_core_step(
    phi: torch.Tensor,
    val: torch.Tensor,
    rho: torch.Tensor,
    P: torch.Tensor,
    b: torch.Tensor,
    jitter: float = 1e-4,
):
    """One literal streaming RLS step, useful for caches and reference tests.

    ``phi=(B,H,d)``, ``val=(B,H,dv)``, ``rho=(B,H)``.  Returns
    ``(prediction, variance, new_P, new_b)``.  Unlike the chunk kernel this
    function also provides a simple reference for the exact update convention.
    """
    if phi.ndim != 3 or val.ndim != 3 or rho.ndim != 2:
        raise ValueError("phi/val must be (B,H,d)/(B,H,dv), rho must be (B,H)")
    B, H, d = phi.shape
    dv = val.shape[-1]
    if val.shape[:2] != (B, H) or rho.shape != (B, H):
        raise ValueError("phi, val, and rho batch/head shapes differ")
    if P.shape != (B, H, d, d) or b.shape != (B, H, d, dv):
        raise ValueError("P or b has an incompatible shape")
    dtype = _core_dtype(phi, val, rho, P, b)
    phi, val, rho, P, b = (t.to(dtype) for t in (phi, val, rho, P, b))
    if bool((rho <= 0).any()) or bool((rho > 1).any()):
        raise ValueError("rho values must be in (0, 1]")
    Pinv = _spd_inverse(P, jitter)
    pred = torch.matmul(phi.unsqueeze(-2), torch.matmul(Pinv, b)).squeeze(-2)
    var = (torch.matmul(phi.unsqueeze(-2), Pinv).squeeze(-2) * phi).sum(-1).clamp_min(0.0)
    P = rho[..., None, None] * P + phi[..., :, None] * phi[..., None, :]
    b = rho[..., None, None] * b + phi[..., :, None] * val[..., None, :]
    return pred, var, P, b


# ---------------------------------------------------------------------------
# Chunked Bayesian online change-point detection
# ---------------------------------------------------------------------------
def bocpd_core_chunked(
    phi: torch.Tensor,
    val: torch.Tensor,
    rho: torch.Tensor,
    P: torch.Tensor,
    b: torch.Tensor,
    weights: torch.Tensor,
    chunk_size: int,
    jitter: float = 1e-4,
    hazard: float = 0.01,
    noise_var: float = 1.0,
    detach_weights: bool = True,
    prior_P: Optional[torch.Tensor] = None,
    prior_b: Optional[torch.Tensor] = None,
    with_aux: bool = True,
):
    """Run R fresh-prior conjugate cores as a chunked BOCPD mixture.

    Shapes are ``phi=(B,H,T,d)``, ``val=(B,H,T,dv)``, ``rho=(B,H,T)``,
    ``P=(B,H,R,d,d)``, ``b=(B,H,R,d,dv)``, and ``weights=(B,H,R)``.  The
    run-length index is measured in BOCPD chunks.  At the start of a chunk,
    hypothesis ``r`` has a posterior fitted to the last ``r`` chunks; hypothesis
    zero is a fresh prior.  The core kernel supplies causal predictions and
    predictive variances *within* the chunk.

    The mixture read for a chunk uses the prior run-length weights.  After the
    chunk, each hypothesis is scored by the product of its Gaussian predictive
    densities for the observed targets.  A growth transition moves ``r -> r+1``
    with probability ``1-hazard``; a change moves to a fresh run zero.  The
    largest run length is forced to change, which makes the finite-R truncation
    explicit rather than silently dropping probability mass.  With R=1 this is
    just the ordinary carried core (the ablation path).

    This is exact token-level BOCPD when ``chunk_size=1``.  For larger chunks,
    change points are resolved at chunk boundaries and weights are constant
    within a chunk; this is the parallel-scan approximation used for training.
    It never uses a target from the current/future chunk to choose that chunk's
    read.  ``prior_P`` and ``prior_b`` specify the fresh state used after a
    change; by default they are taken from hypothesis zero at entry.

    Returns ``(out, aux, new_P, new_b, new_weights)``.  ``out`` has shape
    ``(B,H,T,dv)``.  With ``with_aux=True``, ``aux`` contains the mixed
    predictive variance, information, prior regime weights per token, the final
    posterior before the last transition, boundary change probabilities, and
    expected run length.  With ``with_aux=False``, ``aux`` is ``None`` and only
    the likelihood variances needed for the update are computed.  The final
    state and weights are the prior state for the next chunk, so the function
    can also be used as a streaming reference.
    """
    if phi.ndim != 4 or val.ndim != 4 or rho.ndim != 3:
        raise ValueError("phi/val must be (B,H,T,d)/(B,H,T,dv), rho must be (B,H,T)")
    B, H, T, d = phi.shape
    if val.shape[:3] != (B, H, T) or rho.shape != (B, H, T):
        raise ValueError("phi, val, and rho batch/head/time shapes differ")
    dv = val.shape[-1]
    if P.ndim != 5 or b.ndim != 5 or weights.ndim != 3:
        raise ValueError("P/b must be (B,H,R,d,d)/(B,H,R,d,dv), weights (B,H,R)")
    R = P.shape[2]
    if R < 1:
        raise ValueError("BOCPD needs at least one run-length hypothesis")
    if P.shape != (B, H, R, d, d) or b.shape != (B, H, R, d, dv):
        raise ValueError("P or b has an incompatible shape")
    if weights.shape != (B, H, R):
        raise ValueError("weights has an incompatible shape")
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    if jitter <= 0 or noise_var <= 0:
        raise ValueError("jitter and noise_var must be positive")
    if not 0.0 <= hazard <= 1.0:
        raise ValueError("hazard must be in [0, 1]")

    dtype = _core_dtype(phi, val, rho, P, b, weights)
    phi, val, rho, P, b, weights = (
        tensor.to(dtype) for tensor in (phi, val, rho, P, b, weights)
    )
    valid_rho = torch.isfinite(rho) & (rho > 0) & (rho <= 1)
    if not bool(valid_rho.all()):
        raise ValueError("rho values must be finite and in (0, 1]")
    valid_weights = torch.isfinite(weights) & (weights >= 0)
    if not bool(valid_weights.all()):
        raise ValueError("weights must be finite and non-negative")
    weight_sum = weights.sum(-1, keepdim=True)
    if not bool(torch.isfinite(weight_sum).all()) or bool((weight_sum <= 0).any()):
        raise ValueError("each BOCPD weight vector must have finite positive mass")
    weights = weights / weight_sum
    if detach_weights:
        weights = weights.detach()

    if prior_P is None:
        prior_P = P[:, :, :1].clone()
    if prior_b is None:
        prior_b = b[:, :, :1].clone()
    if prior_P.shape != (B, H, 1, d, d) or prior_b.shape != (B, H, 1, d, dv):
        raise ValueError("prior_P/prior_b must have shape (B,H,1,d,d)/(B,H,1,d,dv)")
    prior_P = prior_P.to(dtype)
    prior_b = prior_b.to(dtype)

    if T == 0:
        out = phi.new_empty((B, H, 0, dv), dtype=dtype)
        aux = {
            "variance": phi.new_empty((B, H, 0), dtype=dtype),
            "information": phi.new_zeros((B, H), dtype=dtype),
            "regime_weights": phi.new_empty((B, H, 0, R), dtype=dtype),
            "regime_posterior": weights.clone(),
            "change_probability": phi.new_empty((B, H, 0), dtype=dtype),
            "expected_run_length": phi.new_empty((B, H, 0), dtype=dtype),
        }
        return out, aux if with_aux else None, P, b, weights

    # Flatten batch, head, and run-length hypotheses into the core's head
    # dimension.  This lets one batched Cholesky call evaluate all R scans.
    phi_r = phi.unsqueeze(2).expand(B, H, R, T, d).reshape(B, H * R, T, d)
    val_r = val.unsqueeze(2).expand(B, H, R, T, dv).reshape(B, H * R, T, dv)
    rho_r = rho.unsqueeze(2).expand(B, H, R, T).reshape(B, H * R, T)
    P_state = P
    b_state = b
    weight_state = weights
    outputs: list[torch.Tensor] = []
    variances: list[torch.Tensor] = []
    informations: list[torch.Tensor] = []
    weight_history: list[torch.Tensor] = []
    change_history: list[torch.Tensor] = []
    run_length_history: list[torch.Tensor] = []
    run_lengths = torch.arange(R, device=phi.device, dtype=dtype)
    final_posterior = weight_state
    likelihood_finite = torch.ones((), device=phi.device, dtype=torch.bool)
    log_two_pi = math.log(2.0 * math.pi)

    for start in range(0, T, chunk_size):
        end = min(start + chunk_size, T)
        C = end - start
        P_flat = P_state.reshape(B, H * R, d, d)
        b_flat = b_state.reshape(B, H * R, d, dv)
        core_result = conjugate_core_chunked(
            phi_r[:, :, start:end],
            val_r[:, :, start:end],
            rho_r[:, :, start:end],
            P_flat,
            b_flat,
            C,
            jitter,
            return_var=True,
            return_info=with_aux,
            validate=False,
        )
        if with_aux:
            out_r, var_r, info_r, P_updated, b_updated = core_result
        else:
            out_r, var_r, P_updated, b_updated = core_result
        out_r = out_r.reshape(B, H, R, C, dv)
        var_r = var_r.reshape(B, H, R, C)
        if with_aux:
            info_r = info_r.reshape(B, H, R)
        P_updated = P_updated.reshape(B, H, R, d, d)
        b_updated = b_updated.reshape(B, H, R, d, dv)

        # The read is the prior predictive mixture, not a posterior that has
        # already seen this chunk's targets.  This is the causal alignment.
        read_weights = weight_state[..., None, None]
        mixed = (read_weights * out_r).sum(dim=2)
        outputs.append(mixed)

        if with_aux:
            within_var = (weight_state.unsqueeze(-1) * var_r).sum(dim=2)
            between_var = ((out_r - mixed.unsqueeze(2)).square().mean(-1)
                           * weight_state.unsqueeze(-1)).sum(dim=2)
            variances.append((within_var + between_var).clamp_min(0.0))
            informations.append((weight_state * info_r).sum(dim=-1))
            weight_history.append(
                weight_state.unsqueeze(2).expand(B, H, C, R)
            )
            run_length_history.append(
                (weight_state * run_lengths).sum(-1).unsqueeze(2).expand(B, H, C)
            )

        # Prequential Gaussian predictive likelihood for this chunk under each
        # run-length hypothesis.  var_r is coefficient uncertainty; noise_var
        # is the observation variance, so the target predictive variance is their
        # sum.  Sum over value dimensions and tokens in the chunk.
        target = val[:, :, start:end].unsqueeze(2)  # B,H,1,C,dv
        residual = target - out_r
        predictive_var = (var_r + noise_var).clamp_min(torch.finfo(dtype).tiny)
        gaussian_nll = 0.5 * (
            residual.square() / predictive_var.unsqueeze(-1)
            + torch.log(predictive_var).unsqueeze(-1)
            + log_two_pi
        )
        log_likelihood = -gaussian_nll.sum(dim=(-1, -2))  # B,H,R
        likelihood_finite = likelihood_finite & torch.isfinite(log_likelihood).all()
        log_weights = torch.where(
            weight_state > 0,
            weight_state.clamp_min(torch.finfo(dtype).tiny).log(),
            torch.full_like(weight_state, -float("inf")),
        )
        log_posterior = log_weights + log_likelihood
        # Stable normalization with a prior fallback for an entirely
        # underflowed row.  Ordinary finite rows use the exact softmax.
        max_log = log_posterior.max(dim=-1, keepdim=True).values
        finite_row = torch.isfinite(max_log)
        safe_max = torch.where(finite_row, max_log, torch.zeros_like(max_log))
        unnormalized = torch.exp(log_posterior - safe_max)
        unnormalized = torch.where(
            torch.isfinite(unnormalized), unnormalized, torch.zeros_like(unnormalized)
        )
        denominator = unnormalized.sum(dim=-1, keepdim=True)
        posterior = unnormalized / denominator.clamp_min(torch.finfo(dtype).tiny)
        posterior = torch.where(
            finite_row & (denominator > 0), posterior, weight_state
        )
        posterior = posterior / posterior.sum(dim=-1, keepdim=True).clamp_min(
            torch.finfo(dtype).tiny
        )
        final_posterior = posterior
        if detach_weights:
            posterior = posterior.detach()

        if R == 1:
            # A one-hypothesis ablation must be identical to the original core,
            # including its carried state; there is no change-point transition.
            next_P, next_b, next_weights = P_updated, b_updated, posterior
            change_probability = torch.zeros_like(posterior[..., 0])
        else:
            hazards = torch.full(
                (R,), hazard, device=phi.device, dtype=dtype
            )
            # Forcing the cap to change is the exact finite-run truncation.
            hazards[-1] = 1.0
            change_mass = (posterior * hazards).sum(dim=-1, keepdim=True)
            growth = posterior * (1.0 - hazards)
            next_weights = torch.cat((change_mass, growth[..., :-1]), dim=-1)
            next_weights = next_weights / next_weights.sum(
                dim=-1, keepdim=True
            ).clamp_min(torch.finfo(dtype).tiny)
            # A changed regime starts at the next chunk with a fresh prior.
            # Growth states retain the just-updated posterior of hypothesis r.
            next_P = torch.cat((prior_P, P_updated[:, :, :-1]), dim=2)
            next_b = torch.cat((prior_b, b_updated[:, :, :-1]), dim=2)
            change_probability = next_weights[..., 0]

        P_state, b_state, weight_state = next_P, next_b, next_weights
        if with_aux:
            change_history.append(
                change_probability.unsqueeze(2).expand(B, H, C)
            )

    if not bool(likelihood_finite):
        raise FloatingPointError("non-finite BOCPD predictive likelihood")
    out = torch.cat(outputs, dim=2)
    if not with_aux:
        return out, None, P_state, b_state, weight_state
    aux = {
        "variance": torch.cat(variances, dim=2),
        "information": torch.stack(informations, dim=-1).sum(-1),
        "regime_weights": torch.cat(weight_history, dim=2),
        "regime_posterior": final_posterior,
        "change_probability": torch.cat(change_history, dim=2),
        "expected_run_length": torch.cat(run_length_history, dim=2),
    }
    return out, aux, P_state, b_state, weight_state


# ---------------------------------------------------------------------------
# Ratchet memory and trunk blocks
# ---------------------------------------------------------------------------
class RatchetMemory(nn.Module):
    def __init__(self, cfg: RatchetConfig):
        super().__init__()
        self.cfg = cfg
        self.H = cfg.n_heads
        self.d = int(cfg.d_head)
        self.dv = int(cfg.d_value)
        self.inner = self.H * self.dv
        self.n_banks = cfg.n_banks
        self.k_proj = nn.Linear(cfg.d_model, self.H * self.d, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, self.inner, bias=False)
        self.g_proj = nn.Linear(cfg.d_model, self.H * self.n_banks, bias=True)
        self.o_gate = nn.Linear(cfg.d_model, self.inner, bias=False)
        self.o_proj = nn.Linear(self.inner, cfg.d_model, bias=False)
        # Core features can have a different width from attention heads, so
        # give them their own RoPE table rather than assuming equal widths.
        self.core_rope = RotaryEmbedding(self.d, cfg.max_seq_len, cfg.rope_theta)
        if cfg.use_uncertainty_gate:
            self.u_gate = nn.Linear(cfg.d_model, self.H, bias=True)
        self.register_buffer("eye_d", torch.eye(self.d), persistent=False)

    def _chunk_size(self, rho_min: float) -> int:
        # Keep cumulative whitening factors above roughly 1e-4.  This changes
        # only the chunk partition, never the exact recurrence or its result.
        if rho_min >= 0.999999:
            return self.cfg.chunk_size
        limit = max(1, int(math.log(1e-4) / math.log(rho_min)))
        return max(1, min(self.cfg.chunk_size, limit))

    def forward(
        self, x: torch.Tensor, rope=None, return_var: bool = False
    ):
        B, T, _ = x.shape
        H, d, dv = self.H, self.d, self.dv
        k = self.k_proj(x).view(B, T, H, d).transpose(1, 2)  # B,H,T,d
        cos, sin = self.core_rope(T, x.device)
        # RoPE is applied to both key and query features.  The core remains
        # exact because its feature map is simply time-dependent.
        k, _ = apply_rope(k, k, cos, sin)
        k = F.normalize(k, dim=-1)
        v = self.v_proj(x).view(B, T, H, dv).transpose(1, 2)
        gates = torch.sigmoid(self.g_proj(x)).view(B, T, H, self.n_banks).transpose(1, 2)

        read_total = torch.zeros(B, H, T, dv, device=x.device, dtype=torch.float32)
        var_total = torch.zeros(B, H, T, device=x.device, dtype=torch.float32)
        info_total = torch.zeros(B, H, device=x.device, dtype=torch.float32)
        target = v
        need_var = return_var or self.cfg.use_uncertainty_gate
        bocpd_aux = []
        for bank in range(self.n_banks):
            rho_min = self.cfg.bank_rho_min[bank % len(self.cfg.bank_rho_min)]
            rho = rho_min + (1.0 - rho_min) * gates[..., bank]
            chunk = self._chunk_size(rho_min)
            if self.cfg.bocpd_regimes:
                R = self.cfg.bocpd_regimes
                eye = self.eye_d.to(dtype=torch.float32)
                Pb = self.cfg.lam * eye.expand(B, H, R, d, d).clone()
                bb = torch.zeros(B, H, R, d, dv, device=x.device, dtype=torch.float32)
                fresh_P = self.cfg.lam * eye.expand(B, H, 1, d, d).clone()
                fresh_b = torch.zeros(
                    B, H, 1, d, dv, device=x.device, dtype=torch.float32
                )
                weights = torch.zeros(B, H, R, device=x.device, dtype=torch.float32)
                weights[..., 0] = 1.0
                if self.cfg.bocpd_chunk_size is not None:
                    chunk = min(chunk, self.cfg.bocpd_chunk_size)
                out, bank_aux, Pb, bb, weights = bocpd_core_chunked(
                    k, target, rho, Pb, bb, weights, chunk, self.cfg.jitter,
                    hazard=self.cfg.bocpd_hazard,
                    noise_var=self.cfg.bocpd_noise_var,
                    detach_weights=self.cfg.bocpd_detach_weights,
                    prior_P=fresh_P, prior_b=fresh_b,
                    with_aux=need_var,
                )
                if need_var:
                    var_total = var_total + bank_aux["variance"]
                    info_total = info_total + bank_aux["information"]
                    bocpd_aux.append(bank_aux)
            else:
                Pb = self.cfg.lam * self.eye_d.to(dtype=torch.float32).expand(B, H, d, d).clone()
                bb = torch.zeros(B, H, d, dv, device=x.device, dtype=torch.float32)
                if need_var:
                    out, var, info, Pb, bb = conjugate_core_chunked(
                        k, target, rho, Pb, bb, chunk, self.cfg.jitter,
                        return_var=True, return_info=True,
                    )
                    var_total = var_total + var
                    info_total = info_total + info
                else:
                    out, Pb, bb = conjugate_core_chunked(
                        k, target, rho, Pb, bb, chunk, self.cfg.jitter,
                    )
            read_total = read_total + out
            # Residual memory ladder: later banks model what earlier timescale
            # banks could not read, while every bank remains an exact RLS core.
            target = v - read_total

        if self.cfg.use_uncertainty_gate:
            # A high predictive key variance reduces the memory gain.  This is
            # a small routing hook, not a claimed calibrated posterior over
            # vocabulary logits.
            variance = var_total / self.n_banks  # B,H,T
            u_logit = self.u_gate(x).view(B, T, H)
            gain = torch.sigmoid(u_logit - torch.log1p(variance).transpose(1, 2))
            read_total = read_total * gain.transpose(1, 2).unsqueeze(-1)

        out = read_total.transpose(1, 2).reshape(B, T, self.inner).to(x.dtype)
        out = out * torch.sigmoid(self.o_gate(x))
        out = self.o_proj(out)
        if return_var:
            aux = {
                "variance": var_total / self.n_banks,
                "information": info_total / self.n_banks,
            }
            if bocpd_aux:
                aux["bocpd"] = bocpd_aux
            return out, aux
        return out


class CausalAttention(nn.Module):
    def __init__(self, cfg: RatchetConfig):
        super().__init__()
        self.H = cfg.n_heads
        self.dh = cfg.d_model // cfg.n_heads
        self.dropout = cfg.dropout
        self.q_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.o_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor, rope) -> torch.Tensor:
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.H, self.dh).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.H, self.dh).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.H, self.dh).transpose(1, 2)
        cos, sin = rope(T, x.device)
        q, k = apply_rope(q, k, cos, sin)
        o = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.dropout if self.training else 0.0, is_causal=True
        )
        o = o.transpose(1, 2).reshape(B, T, self.H * self.dh)
        return self.o_proj(o)


class SwiGLU(nn.Module):
    def __init__(self, cfg: RatchetConfig):
        super().__init__()
        hidden = cfg.d_ff
        self.fc1 = nn.Linear(cfg.d_model, hidden, bias=False)
        self.fc3 = nn.Linear(cfg.d_model, hidden, bias=False)
        self.fc2 = nn.Linear(hidden, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.silu(self.fc1(x)) * self.fc3(x))


class RatchetBlock(nn.Module):
    def __init__(self, cfg: RatchetConfig, use_attn: bool):
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model)
        self.mixer = CausalAttention(cfg) if use_attn else RatchetMemory(cfg)
        self.use_attn = use_attn
        self.norm2 = RMSNorm(cfg.d_model)
        self.mlp = SwiGLU(cfg)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor, rope, return_var: bool = False):
        h = self.norm1(x)
        if self.use_attn:
            x = x + self.dropout(self.mixer(h, rope))
            aux = None
        else:
            mixed = self.mixer(h, rope, return_var=return_var)
            if return_var:
                mixed, aux = mixed
            else:
                aux = None
            x = x + self.dropout(mixed)
        x = x + self.dropout(self.mlp(self.norm2(x)))
        return (x, aux) if return_var else x


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
class RatchetLM(nn.Module):
    architecture = "ratchet"

    def __init__(self, cfg: RatchetConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.rope = RotaryEmbedding(
            cfg.d_model // cfg.n_heads, cfg.max_seq_len, cfg.rope_theta
        )
        self.blocks = nn.ModuleList(
            RatchetBlock(
                cfg,
                use_attn=(cfg.attn_every > 0 and (i + 1) % cfg.attn_every == 0),
            )
            for i in range(cfg.n_layers)
        )
        self.norm = RMSNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.head.weight = self.embed.weight
        self.apply(self._init_weights)
        if cfg.bohning_output:
            # A fresh Böhning run uses a zero prior mean.  The head tensor is
            # kept as a fixed zero tensor for checkpoint/layout compatibility;
            # it is not an additional gradient-trained output head.
            self.head.weight.data.zero_()
            self.head.weight.requires_grad_(False)
            if cfg.bohning_carry_state:
                scale = cfg.bohning_prior_precision / cfg.bohning_curvature
                self.register_buffer(
                    "bohning_P", scale * torch.eye(cfg.d_model), persistent=True
                )
                prior_mean = self.head.weight.detach().float().clone()
                prior_mean = prior_mean - prior_mean.mean(dim=0, keepdim=True)
                self.register_buffer(
                    "bohning_b", scale * prior_mean.transpose(0, 1), persistent=True
                )
        if cfg.resid_scale:
            scale = (2 * cfg.n_layers) ** -0.5
            for block in self.blocks:
                block.mixer.o_proj.weight.data *= scale
                block.mlp.fc2.weight.data *= scale

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        input_ids: torch.Tensor,
        return_aux: bool = False,
        target_ids: torch.Tensor | None = None,
    ):
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape (batch, time)")
        time = input_ids.shape[1]
        if time < 1 or time > self.cfg.max_seq_len:
            raise ValueError(
                f"sequence length must be in [1, {self.cfg.max_seq_len}], got {time}"
            )
        x = self.embed(input_ids)
        aux_blocks = []
        for block in self.blocks:
            if return_aux:
                x, aux = block(x, self.rope, return_var=True)
                if aux is not None:
                    aux_blocks.append(aux)
            else:
                x = block(x, self.rope)
        hidden = self.norm(x)
        aux: dict = {"blocks": aux_blocks}
        if self.cfg.bohning_output and self.cfg.bohning_carry_state:
            from .bohning import (
                bohning_output_batch_update,
                bohning_output_predict,
                bohning_output_sequential_update,
            )

            B, T = input_ids.shape
            if target_ids is None:
                target_ids = torch.cat((input_ids[:, 1:], input_ids[:, :1]), dim=1)
                target_mask = torch.cat(
                    (torch.ones(B, time - 1, device=x.device),
                     torch.zeros(B, 1, device=x.device)), dim=1
                )
            else:
                if target_ids.shape != input_ids.shape:
                    raise ValueError("target_ids must have the same shape as input_ids")
                target_mask = None
            if return_aux:
                logits, output_variance = bohning_output_predict(
                    hidden, self.bohning_P, self.bohning_b,
                    curvature=self.cfg.bohning_curvature,
                    jitter=self.cfg.jitter, return_var=True,
                )
                aux["output_posterior"] = {"variance": output_variance}
            else:
                logits = bohning_output_predict(
                    hidden, self.bohning_P, self.bohning_b,
                    curvature=self.cfg.bohning_curvature, jitter=self.cfg.jitter,
                )
            if self.training:
                # Logits above use the incoming posterior.  Only now observe the
                # batch and carry the updated sufficient statistics to the next
                # training forward pass.  Evaluation never takes this branch.
                with torch.no_grad():
                    # Forgetting once per batch avoids applying a very small
                    # decay thousands of times within one shuffled batch.  Both
                    # natural parameters are scaled together, so the incoming
                    # posterior mean is unchanged before the batch update.
                    decay = self.cfg.bohning_decay
                    update_args = {
                        "target_mask": target_mask,
                        "curvature": self.cfg.bohning_curvature,
                        "jitter": self.cfg.jitter,
                    }
                    if self.cfg.bohning_update_chunk_size is None:
                        new_P, new_b = bohning_output_batch_update(
                            hidden.detach(), target_ids,
                            self.bohning_P * decay, self.bohning_b * decay,
                            rho=1.0, **update_args,
                        )
                    else:
                        new_P, new_b = bohning_output_sequential_update(
                            hidden.detach(), target_ids,
                            self.bohning_P * decay, self.bohning_b * decay,
                            chunk_size=self.cfg.bohning_update_chunk_size,
                            **update_args,
                        )
                    self.bohning_P.copy_(new_P)
                    self.bohning_b.copy_(new_b)
        elif self.cfg.bohning_output:
            from .bohning import bohning_output_chunked

            if target_ids is None:
                # At position t the model predicts input_ids[t+1].  Only after
                # that prediction does the shifted input supply the target.  The
                # final dummy target cannot affect any returned logits.
                target_ids = torch.cat((input_ids[:, 1:], input_ids[:, :1]), dim=1)
            B, T = input_ids.shape
            rho = torch.full(
                (B, T), self.cfg.bohning_decay, device=x.device, dtype=torch.float32
            )
            scale = self.cfg.bohning_prior_precision / self.cfg.bohning_curvature
            eye = torch.eye(self.cfg.d_model, device=x.device, dtype=torch.float32)
            P = scale * eye.unsqueeze(0).expand(B, -1, -1).clone()
            prior_mean = self.head.weight.detach().to(dtype=torch.float32)
            prior_mean = prior_mean - prior_mean.mean(dim=0, keepdim=True)
            b = (scale * prior_mean.transpose(0, 1)).unsqueeze(0).expand(B, -1, -1).clone()
            chunk = self.cfg.bohning_chunk_size or self.cfg.chunk_size
            if return_aux:
                logits, output_aux, _P, _b = bohning_output_chunked(
                    hidden,
                    target_ids,
                    rho,
                    P,
                    b,
                    chunk,
                    curvature=self.cfg.bohning_curvature,
                    jitter=self.cfg.jitter,
                    n_passes=self.cfg.bohning_passes,
                    detach_chunks=self.cfg.bohning_detach_chunks,
                    return_aux=True,
                )
                aux["output_posterior"] = output_aux
            else:
                logits, _P, _b = bohning_output_chunked(
                    hidden,
                    target_ids,
                    rho,
                    P,
                    b,
                    chunk,
                    curvature=self.cfg.bohning_curvature,
                    jitter=self.cfg.jitter,
                    n_passes=self.cfg.bohning_passes,
                    detach_chunks=self.cfg.bohning_detach_chunks,
                )
        else:
            logits = self.head(hidden)
        if return_aux:
            return logits, aux
        return logits

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    num_params = parameter_count

    @torch.no_grad()
    def generate(
        self,
        tokens: torch.Tensor,
        max_new_tokens: int = 64,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
    ) -> torch.Tensor:
        """Generate by recomputing the finite context (simple, correct baseline)."""
        self.eval()
        for _ in range(max_new_tokens):
            context = tokens[:, -self.cfg.max_seq_len:]
            logits = self.forward(context)[:, -1, :] / max(temperature, 1e-5)
            if top_k:
                threshold = torch.topk(logits, top_k).values[:, [-1]]
                logits = logits.masked_fill(logits < threshold, -float("inf"))
            if temperature > 0:
                next_id = torch.multinomial(F.softmax(logits, dim=-1), 1)
            else:
                next_id = logits.argmax(dim=-1, keepdim=True)
            tokens = torch.cat((tokens, next_id), dim=1)
        return tokens


# ---------------------------------------------------------------------------
# Portable checkpoints
# ---------------------------------------------------------------------------
def save_model_checkpoint(path: str | os.PathLike[str], model: RatchetLM, **extra) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": 1,
        "architecture": "ratchet",
        "model_config": asdict(model.cfg),
        "model_state": {key: value.detach().cpu() for key, value in model.state_dict().items()},
        **extra,
    }
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def load_model_checkpoint(
    path: str | os.PathLike[str], device: torch.device | str = "cpu"
) -> tuple[RatchetLM, dict]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    cfg = RatchetConfig(**payload["model_config"])
    model = RatchetLM(cfg)
    model.load_state_dict(payload["model_state"])
    model.to(device)
    return model, payload


__all__ = [
    "RatchetConfig",
    "RatchetLM",
    "RatchetMemory",
    "apply_rope",
    "bocpd_core_chunked",
    "conjugate_core_chunked",
    "conjugate_core_step",
    "load_model_checkpoint",
    "save_model_checkpoint",
]
