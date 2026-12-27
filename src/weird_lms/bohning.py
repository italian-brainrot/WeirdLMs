"""Böhning's full multinomial output-head posterior.

For vocabulary logits ``z = W x``, the multinomial log-likelihood has observed
information ``(diag(p) - p p^T) ⊗ x x^T``.  Böhning's bound uses

    diag(p) - p p^T <= 1/2 (I - 11^T / V).

The right-hand side is zero on the class-mean direction and one half on the
identifiable (centered) logit directions.  Consequently, with an isotropic
Gaussian prior, the posterior over the identifiable weights has a Kronecker
covariance ``C ⊗ A^-1``: one full ``d x d`` feature precision is shared by all
vocabulary contrasts.  This is a full posterior over all output weights in the
identifiable subspace, not a diagonal or low-rank weight approximation.  The
class-mean direction is unidentifiable and remains at its prior.

The implementation uses natural parameters ``P = A / curvature`` and
``b = B / curvature``.  If ``m = P^-1 b`` is the posterior mean logit vector,
one observation has the exact Böhning lower-bound update

    P <- rho P + x x^T
    b <- rho b + x (m + (one_hot(y) - softmax(m)) / curvature)^T.

This is the same scaled recurrence as the Ratchet conjugate core, but the
pseudo-target depends on the causal prediction.  A token-level step is provided
as a reference.  The chunked implementation evaluates that recurrence with
causal Cholesky chunks and a small fixed-point iteration.  Every pass reads only
pseudo-targets from earlier positions; hence no current or future target can
affect a prediction.  With chunk size one it is exactly the streaming update.
Larger chunks are a causal approximation, analogous to chunked BOCPD.

All posterior arithmetic is float32 (or float64 for float64 inputs), including
when the surrounding network uses autocast.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def _validate_inputs(
    phi: torch.Tensor,
    target_ids: torch.Tensor,
    rho: torch.Tensor | None,
    P: torch.Tensor,
    b: torch.Tensor,
    *,
    curvature: float,
    jitter: float,
) -> None:
    if phi.ndim != 3:
        raise ValueError("phi must have shape (batch, time, d)")
    B, T, d = phi.shape
    if target_ids.shape != (B, T):
        raise ValueError("target_ids must have shape (batch, time)")
    if P.shape != (B, d, d):
        raise ValueError("P must have shape (batch, d, d)")
    if b.ndim != 3 or b.shape[:2] != (B, d):
        raise ValueError("b must have shape (batch, d, vocab)")
    if rho is not None and rho.shape != (B, T):
        raise ValueError("rho must have shape (batch, time)")
    if curvature < 0.5:
        raise ValueError("curvature must be at least 0.5 for Böhning's multinomial bound")
    if jitter <= 0:
        raise ValueError("jitter must be positive")


def _prepare(
    phi: torch.Tensor,
    target_ids: torch.Tensor,
    rho: torch.Tensor | None,
    P: torch.Tensor,
    b: torch.Tensor,
    *,
    curvature: float,
    jitter: float,
):
    """Validate, cast, and center the identifiable natural-mean state."""
    # Imported lazily to keep this module independent of Ratchet-LM's module
    # initialization order.  The helpers are shared with the core implementation.
    from .ratchet import _core_dtype

    _validate_inputs(
        phi, target_ids, rho, P, b, curvature=curvature, jitter=jitter
    )
    B, T, _d = phi.shape
    V = b.shape[-1]
    if V < 2:
        raise ValueError("Böhning's multinomial posterior needs at least two classes")
    dtype = _core_dtype(phi, P, b, rho) if rho is not None else _core_dtype(phi, P, b)
    phi, P, b = (tensor.to(dtype) for tensor in (phi, P, b))
    if rho is None:
        rho = torch.ones(B, T, device=phi.device, dtype=dtype)
    else:
        rho = rho.to(dtype)
    if not bool(torch.isfinite(rho).all()) or bool((rho <= 0).any()) or bool((rho > 1).any()):
        raise ValueError("rho values must be finite and in (0, 1]")
    target_ids = target_ids.to(device=phi.device, dtype=torch.long)
    if bool((target_ids < 0).any()) or bool((target_ids >= V).any()):
        raise ValueError("target_ids contain a vocabulary index out of range")
    P = 0.5 * (P + P.transpose(-1, -2))
    # Softmax is invariant to a common class-mean logit.  Project it out so the
    # stored natural mean represents only identifiable vocabulary contrasts.
    b = b - b.mean(dim=-1, keepdim=True)
    return phi, target_ids, rho, P, b, dtype


def bohning_output_step(
    phi: torch.Tensor,
    target_ids: torch.Tensor,
    rho: torch.Tensor | None,
    P: torch.Tensor,
    b: torch.Tensor,
    *,
    curvature: float = 0.5,
    jitter: float = 1e-4,
):
    """One literal causal Böhning posterior update.

    Shapes are ``phi=(B,d)``, ``target_ids=(B,)``, ``rho=(B,)``,
    ``P=(B,d,d)``, and ``b=(B,d,V)``.  Returns ``(logits, variance, P, b)``.
    ``logits`` is the posterior-mean prediction before observing the target;
    ``variance`` is the scalar coefficient of the centered logit covariance
    ``C = I - 11^T/V``.  The full covariance is therefore ``variance * C``.
    """
    from .ratchet import _spd_inverse

    phi, target_ids, rho, P, b, dtype = _prepare(
        phi.unsqueeze(1) if phi.ndim == 2 else phi,
        target_ids.unsqueeze(1) if target_ids.ndim == 1 else target_ids,
        rho.unsqueeze(1) if rho is not None and rho.ndim == 1 else rho,
        P,
        b,
        curvature=curvature,
        jitter=jitter,
    )
    if phi.shape[1] != 1:
        raise ValueError("bohning_output_step expects one token at a time")
    phi = phi[:, 0]
    target_ids = target_ids[:, 0]
    rho = rho[:, 0]
    Pinv = _spd_inverse(P, jitter)
    logits = torch.matmul(phi.unsqueeze(1), torch.matmul(Pinv, b)).squeeze(1)
    variance = (
        (torch.matmul(phi.unsqueeze(1), Pinv).squeeze(1) * phi).sum(-1).clamp_min(0.0)
        / curvature
    )
    probabilities = F.softmax(logits, dim=-1)
    gradient = F.one_hot(target_ids, b.shape[-1]).to(dtype) - probabilities
    pseudo_target = logits + gradient / curvature
    new_P = rho[:, None, None] * P + phi[:, :, None] * phi[:, None, :]
    new_b = rho[:, None, None] * b + phi[:, :, None] * pseudo_target[:, None, :]
    new_b = new_b - new_b.mean(dim=-1, keepdim=True)
    return logits, variance, new_P, new_b


def bohning_output_predict(
    phi: torch.Tensor,
    P: torch.Tensor,
    b: torch.Tensor,
    *,
    curvature: float = 0.5,
    jitter: float = 1e-4,
    return_var: bool = False,
):
    """Predict logits from a shared posterior without observing targets.

    ``phi=(B,T,d)`` and either global ``P=(d,d)``, ``b=(d,V)`` or batched
    states with a leading batch dimension.  The optional variance has shape
    ``(B,T)`` and is the scalar in the centered logit covariance.
    """
    from .ratchet import _core_dtype, _spd_inverse

    if curvature < 0.5:
        raise ValueError("curvature must be at least 0.5 for Böhning's multinomial bound")
    if phi.ndim != 3 or P.ndim not in (2, 3) or b.ndim not in (2, 3):
        raise ValueError("expected phi=(B,T,d), P=(d,d) or (B,d,d), and b=(d,V) or (B,d,V)")
    global_state = P.ndim == 2
    if global_state:
        P, b = P.unsqueeze(0), b.unsqueeze(0)
    if P.shape[0] != b.shape[0] or P.shape[-1] != phi.shape[-1] or b.shape[-2] != phi.shape[-1]:
        raise ValueError("posterior state and phi have incompatible shapes")
    dtype = _core_dtype(phi, P, b)
    phi, P, b = (tensor.to(dtype) for tensor in (phi, P, b))
    Pinv = _spd_inverse(P, jitter)
    logits = torch.matmul(phi, torch.matmul(Pinv, b))
    if not return_var:
        return logits
    variance = ((torch.matmul(phi, Pinv) * phi).sum(-1).clamp_min(0.0) / curvature)
    return logits, variance


def bohning_output_batch_update(
    phi: torch.Tensor,
    target_ids: torch.Tensor,
    P: torch.Tensor,
    b: torch.Tensor,
    *,
    rho: torch.Tensor | float | None = None,
    target_mask: torch.Tensor | None = None,
    curvature: float = 0.5,
    jitter: float = 1e-4,
):
    """Apply one shared-posterior update to a batch of observed pairs.

    The pseudo-targets are evaluated at the incoming posterior mean.  The
    sufficient statistics are then accumulated in row-major order, with
    optional per-observation decay and masks.  This is the batch counterpart
    of :func:`bohning_output_step`; it is used after a training forward pass so
    the batch's targets never affect that pass's logits.
    """
    from .ratchet import _spd_inverse

    if phi.ndim != 3 or target_ids.shape != phi.shape[:2]:
        raise ValueError("phi and target_ids must have shape (B,T,d) and (B,T)")
    if P.ndim != 2 or b.ndim != 2 or P.shape != (phi.shape[-1], phi.shape[-1]):
        raise ValueError("global P and b must have shapes (d,d) and (d,V)")
    if b.shape[0] != phi.shape[-1]:
        raise ValueError("b has an incompatible feature dimension")
    if target_mask is not None and target_mask.shape != target_ids.shape:
        raise ValueError("target_mask must have shape (B,T)")
    B, T, d = phi.shape
    N = B * T
    V = b.shape[-1]
    flat_phi = phi.reshape(1, N, d)
    flat_target = target_ids.reshape(1, N)
    if rho is None:
        flat_rho = None
    elif torch.is_tensor(rho):
        if rho.shape != (B, T):
            raise ValueError("tensor rho must have shape (B,T)")
        flat_rho = rho.reshape(1, N)
    else:
        flat_rho = torch.full((1, N), float(rho), device=phi.device)
    flat_mask = (
        torch.ones(1, N, device=phi.device)
        if target_mask is None else target_mask.reshape(1, N)
    )
    flat_phi, flat_target, flat_rho, P1, b1, dtype = _prepare(
        flat_phi, flat_target, flat_rho, P.unsqueeze(0), b.unsqueeze(0),
        curvature=curvature, jitter=jitter,
    )
    x = flat_phi.reshape(N, d)
    y = flat_target.reshape(N)
    r = flat_rho.reshape(N)
    mask = flat_mask.to(device=x.device, dtype=dtype).reshape(N).clamp(0, 1)
    P = P1[0]
    b = b1[0]
    Pinv = _spd_inverse(P.unsqueeze(0), jitter)[0]
    base = torch.matmul(x, torch.matmul(Pinv, b))
    gradient = F.one_hot(y, V).to(dtype) - F.softmax(base, dim=-1)
    pseudo_target = base + gradient / curvature

    # If observation t is skipped, its decay is one and it contributes no
    # rank-one update.  Otherwise weight_t is the product of decays after t.
    effective_rho = torch.where(mask > 0, r, torch.ones_like(r))
    log_rho = torch.log(effective_rho)
    suffix = torch.cumsum(log_rho.flip(0), dim=0).flip(0)
    decay_weight = torch.exp(suffix - log_rho)
    observation_weight = mask * decay_weight
    total_rho = torch.exp(log_rho.sum())
    weighted_x = x * observation_weight[:, None]
    new_P = total_rho * P + weighted_x.transpose(0, 1) @ x
    new_b = total_rho * b + weighted_x.transpose(0, 1) @ pseudo_target
    new_b = new_b - new_b.mean(dim=-1, keepdim=True)
    return new_P, new_b


def bohning_output_sequential_update(
    phi: torch.Tensor,
    target_ids: torch.Tensor,
    P: torch.Tensor,
    b: torch.Tensor,
    *,
    chunk_size: int,
    target_mask: torch.Tensor | None = None,
    curvature: float = 0.5,
    jitter: float = 1e-4,
):
    """Accumulate a batch in sequential sufficient-statistic chunks.

    Unlike :func:`bohning_output_batch_update`, pseudo-targets are recomputed
    from the latest posterior at each chunk.  The caller has already produced
    all logits, so this update cannot leak batch targets into those logits.
    Decay, if desired, is applied by the caller before invoking this function.
    """
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    if phi.ndim != 3 or target_ids.shape != phi.shape[:2]:
        raise ValueError("phi and target_ids must have shape (B,T,d) and (B,T)")
    B, T, d = phi.shape
    N = B * T
    flat_phi = phi.reshape(N, d)
    flat_target = target_ids.reshape(N)
    flat_mask = (
        None if target_mask is None else target_mask.reshape(N)
    )
    for start in range(0, N, chunk_size):
        end = min(start + chunk_size, N)
        mask = None if flat_mask is None else flat_mask[start:end].unsqueeze(0)
        P, b = bohning_output_batch_update(
            flat_phi[start:end].unsqueeze(0),
            flat_target[start:end].unsqueeze(0),
            P,
            b,
            rho=1.0,
            target_mask=mask,
            curvature=curvature,
            jitter=jitter,
        )
    return P, b


def bohning_output_chunked(
    phi: torch.Tensor,
    target_ids: torch.Tensor,
    rho: torch.Tensor | None,
    P: torch.Tensor,
    b: torch.Tensor,
    chunk_size: int,
    *,
    curvature: float = 0.5,
    jitter: float = 1e-4,
    n_passes: int = 2,
    detach_chunks: bool = True,
    return_aux: bool = False,
):
    """Evaluate causal Böhning updates in vectorized Cholesky chunks.

    Shapes are ``phi=(B,T,d)``, ``target_ids=(B,T)``, ``rho=(B,T)`` (or
    ``None`` for no decay), ``P=(B,d,d)``, and ``b=(B,d,V)``.  The returned
    state is after the final observed target.  Normally the return value is
    ``(logits, P, b)``; with ``return_aux=True`` it is
    ``(logits, {"variance": variance}, P, b)``.

    At each chunk, the initial pseudo-target is computed from the chunk-start
    posterior mean.  Each subsequent pass recomputes it from the preceding
    pass's causal predictions.  The final pass also supplies the carried state.
    Thus ``n_passes=1`` is a linearized chunk update and larger values refine
    the within-chunk feedback.  ``detach_chunks=True`` truncates backpropagation
    at chunk boundaries; set it to false for full backpropagation through the
    online posterior recurrence.
    """
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    if n_passes < 1:
        raise ValueError("n_passes must be positive")
    phi, target_ids, rho, P, b, dtype = _prepare(
        phi, target_ids, rho, P, b, curvature=curvature, jitter=jitter
    )
    from .ratchet import _spd_inverse, conjugate_core_chunked

    B, T, _d = phi.shape
    V = b.shape[-1]
    if T == 0:
        logits = phi.new_empty((B, 0, V))
        if return_aux:
            return logits, {"variance": phi.new_empty((B, 0))}, P, b
        return logits, P, b

    outputs: list[torch.Tensor] = []
    variances: list[torch.Tensor] = []
    for start in range(0, T, chunk_size):
        end = min(start + chunk_size, T)
        C = end - start
        if detach_chunks:
            # Truncated backpropagation through the online state, while retaining
            # gradients through all hidden features in this chunk.
            P, b = P.detach(), b.detach()
        b = b - b.mean(dim=-1, keepdim=True)
        p = phi[:, start:end]
        r = rho[:, start:end]
        targets = target_ids[:, start:end]
        one_hot = F.one_hot(targets, V).to(dtype)
        p4, r4 = p.unsqueeze(1), r.unsqueeze(1)
        P4, b4 = P.unsqueeze(1), b.unsqueeze(1)

        # Chunk-start posterior-mean logits.  This is also the exact prediction
        # for a one-token chunk and the initial linearization for larger chunks.
        Pinv = _spd_inverse(P4, jitter)
        base = torch.matmul(p4, torch.matmul(Pinv, b4)).squeeze(1)
        pseudo_target = base + (one_hot - F.softmax(base, dim=-1)) / curvature

        out = None
        var = None
        for pass_index in range(n_passes):
            final_pass = pass_index == n_passes - 1
            if final_pass and return_aux:
                out4, var4, P_new4, b_new4 = conjugate_core_chunked(
                    p4,
                    pseudo_target.unsqueeze(1),
                    r4,
                    P4,
                    b4,
                    C,
                    jitter,
                    return_var=True,
                    return_info=False,
                    validate=False,
                )
                var = var4.squeeze(1) / curvature
            else:
                out4, P_new4, b_new4 = conjugate_core_chunked(
                    p4,
                    pseudo_target.unsqueeze(1),
                    r4,
                    P4,
                    b4,
                    C,
                    jitter,
                    return_var=False,
                    return_info=False,
                    validate=False,
                )
            out = out4.squeeze(1)
            if not final_pass:
                # This target is used only by later positions in the next pass;
                # the causal core's strictly-lower solve prevents target leakage.
                pseudo_target = out + (
                    one_hot - F.softmax(out, dim=-1)
                ) / curvature

        P = P_new4.squeeze(1)
        b = b_new4.squeeze(1)
        b = b - b.mean(dim=-1, keepdim=True)
        outputs.append(out)
        if return_aux:
            variances.append(var)

    logits = torch.cat(outputs, dim=1)
    if return_aux:
        return logits, {"variance": torch.cat(variances, dim=1)}, P, b
    return logits, P, b


__all__ = [
    "bohning_output_batch_update",
    "bohning_output_chunked",
    "bohning_output_predict",
    "bohning_output_sequential_update",
    "bohning_output_step",
]
