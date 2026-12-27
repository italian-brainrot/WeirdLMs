import pytest
import torch
import torch.nn.functional as F

from weird_lms.bohning import (
    bohning_output_batch_update,
    bohning_output_chunked,
    bohning_output_sequential_update,
    bohning_output_step,
)
from weird_lms.ratchet import (
    RatchetConfig,
    RatchetLM,
    load_model_checkpoint,
    save_model_checkpoint,
)


def _direct_step(phi, target, rho, P, b, curvature, jitter=1e-12):
    """Literal update in the original, unscaled Gaussian natural parameters."""
    A = curvature * P
    natural = curvature * b
    mean = torch.linalg.solve(A, natural)
    logits = torch.einsum("bd,bdv->bv", phi, mean)
    gradient = F.one_hot(target, b.shape[-1]).to(phi.dtype) - F.softmax(logits, -1)
    variance = torch.einsum(
        "bd,bde,be->b", phi, torch.linalg.inv(A), phi
    ).clamp_min(0)
    xx = phi[:, :, None] * phi[:, None, :]
    new_A = rho[:, None, None] * A + curvature * xx
    new_natural = (
        rho[:, None, None] * natural
        + curvature * (xx @ mean)
        + phi[:, :, None] * gradient[:, None, :]
    )
    return logits, variance, new_A / curvature, new_natural / curvature


def _state(dtype=torch.float64):
    torch.manual_seed(42)
    B, d, V, T = 2, 4, 7, 6
    curvature = 0.5
    phi = torch.randn(B, T, d, dtype=dtype)
    target = torch.randint(0, V, (B, T))
    rho = torch.rand(B, T, dtype=dtype) * 0.2 + 0.8
    A = torch.randn(B, d, d, dtype=dtype) * 0.2
    A = A @ A.transpose(-1, -2) + 1.3 * torch.eye(d, dtype=dtype)
    mean = torch.randn(B, V, d, dtype=dtype) * 0.2
    mean = mean - mean.mean(dim=1, keepdim=True)
    P = A / curvature
    b = A @ mean.transpose(1, 2) / curvature
    return phi, target, rho, P, b, curvature


def test_step_matches_direct_gaussian_bohning_update():
    phi, target, rho, P, b, curvature = _state()
    expected = []
    actual = []
    P_expected, b_expected = P.clone(), b.clone()
    P_actual, b_actual = P.clone(), b.clone()
    for t in range(phi.shape[1]):
        expected.append(
            _direct_step(
                phi[:, t], target[:, t], rho[:, t], P_expected, b_expected, curvature
            )
        )
        P_expected, b_expected = expected[-1][2], expected[-1][3]
        actual.append(
            bohning_output_step(
                phi[:, t], target[:, t], rho[:, t], P_actual, b_actual,
                curvature=curvature, jitter=1e-12,
            )
        )
        P_actual, b_actual = actual[-1][2], actual[-1][3]
    for got, want in zip(actual, expected):
        for got_tensor, want_tensor in zip(got, want):
            torch.testing.assert_close(got_tensor, want_tensor, atol=3e-10, rtol=3e-10)


def test_one_token_chunks_match_streaming_and_future_targets_are_causal():
    phi, target, rho, P, b, curvature = _state()
    stream = []
    P_stream, b_stream = P.clone(), b.clone()
    for t in range(phi.shape[1]):
        result = bohning_output_step(
            phi[:, t], target[:, t], rho[:, t], P_stream, b_stream,
            curvature=curvature, jitter=1e-12,
        )
        stream.append(result)
        P_stream, b_stream = result[2], result[3]
    logits, aux, P_chunk, b_chunk = bohning_output_chunked(
        phi, target, rho, P, b, 1, curvature=curvature, jitter=1e-12,
        n_passes=1, return_aux=True,
    )
    torch.testing.assert_close(logits, torch.stack([x[0] for x in stream], dim=1), atol=3e-10, rtol=3e-10)
    torch.testing.assert_close(aux["variance"], torch.stack([x[1] for x in stream], dim=1), atol=3e-10, rtol=3e-10)
    torch.testing.assert_close(P_chunk, P_stream, atol=3e-10, rtol=3e-10)
    torch.testing.assert_close(b_chunk, b_stream, atol=3e-10, rtol=3e-10)

    changed_target = target.clone()
    changed_target[:, 4:] = (changed_target[:, 4:] + 1) % b.shape[-1]
    changed_logits, _, _ = bohning_output_chunked(
        phi, changed_target, rho, P, b, 3, curvature=curvature,
        jitter=1e-12, n_passes=3,
    )
    original_logits, _, _ = bohning_output_chunked(
        phi, target, rho, P, b, 3, curvature=curvature,
        jitter=1e-12, n_passes=3,
    )
    torch.testing.assert_close(original_logits[:, :4], changed_logits[:, :4], atol=2e-9, rtol=2e-9)


def test_batch_and_sequential_updates_match_literal_references():
    phi, target, rho, P, b, curvature = _state()
    # One observation with decay checks the scaled natural-parameter update
    # directly, including a non-diagonal prior and a nonzero centered mean.
    expected = bohning_output_step(
        phi[0:1, 0], target[0:1, 0], rho[0:1, 0], P[0:1], b[0:1],
        curvature=curvature, jitter=1e-12,
    )
    actual_P, actual_b = bohning_output_batch_update(
        phi[0:1, 0:1], target[0:1, 0:1], P[0], b[0],
        rho=rho[0:1, 0:1], curvature=curvature, jitter=1e-12,
    )
    torch.testing.assert_close(actual_P, expected[2][0], atol=3e-10, rtol=3e-10)
    torch.testing.assert_close(actual_b, expected[3][0], atol=3e-10, rtol=3e-10)

    # With one-observation chunks, recomputing each pseudo-target is exactly
    # the literal streaming recurrence (with no decay in this reference).
    stream_P, stream_b = P[0:1].clone(), b[0:1].clone()
    for t in range(phi.shape[1]):
        result = bohning_output_step(
            phi[0:1, t], target[0:1, t], torch.ones(1, dtype=phi.dtype),
            stream_P, stream_b, curvature=curvature, jitter=1e-12,
        )
        stream_P, stream_b = result[2], result[3]
    sequential_P, sequential_b = bohning_output_sequential_update(
        phi[0:1], target[0:1], P[0], b[0], chunk_size=1,
        curvature=curvature, jitter=1e-12,
    )
    torch.testing.assert_close(sequential_P, stream_P[0], atol=3e-10, rtol=3e-10)
    torch.testing.assert_close(sequential_b, stream_b[0], atol=3e-10, rtol=3e-10)


@pytest.mark.parametrize("detach_chunks", [True, False])
def test_chunked_posterior_has_finite_gradients(detach_chunks):
    phi, target, rho, P, b, curvature = _state(dtype=torch.float32)
    phi = phi.requires_grad_()
    logits, new_P, new_b = bohning_output_chunked(
        phi, target, rho, P, b, 3, curvature=curvature,
        n_passes=2, detach_chunks=detach_chunks,
    )
    (logits.square().mean() + new_P.square().mean() + new_b.square().mean()).backward()
    assert torch.isfinite(phi.grad).all()
    assert torch.isfinite(logits).all()
    assert torch.isfinite(new_P).all() and torch.isfinite(new_b).all()


def _small_bohning_config(**overrides):
    values = {
        "vocab_size": 19,
        "d_model": 16,
        "n_layers": 2,
        "n_heads": 2,
        "d_ff": 32,
        "max_seq_len": 12,
        "d_head": 4,
        "d_value": 4,
        "chunk_size": 4,
        "attn_every": 2,
        "bohning_output": True,
        "bohning_carry_state": False,
        "bohning_chunk_size": 4,
        "bohning_passes": 2,
    }
    values.update(overrides)
    return RatchetConfig(**values)


def test_model_bohning_aux_causality_and_checkpoint(tmp_path):
    torch.manual_seed(8)
    model = RatchetLM(_small_bohning_config()).eval()
    assert not model.head.weight.requires_grad
    ids = torch.randint(0, 19, (2, 8))
    logits, aux = model(ids, return_aux=True)
    assert logits.shape == (2, 8, 19)
    assert aux["output_posterior"]["variance"].shape == (2, 8)
    assert torch.isfinite(aux["output_posterior"]["variance"]).all()
    changed = ids.clone()
    changed[:, 6:] = torch.randint(0, 19, (2, 2))
    with torch.no_grad():
        original = model(ids)
        changed_logits = model(changed)
    torch.testing.assert_close(original[:, :6], changed_logits[:, :6], atol=2e-5, rtol=2e-5)

    path = tmp_path / "bohning.pt"
    save_model_checkpoint(path, model, step=7)
    loaded, payload = load_model_checkpoint(path)
    assert payload["model_config"]["bohning_output"] is True
    assert not loaded.head.weight.requires_grad
    with torch.no_grad():
        torch.testing.assert_close(loaded(ids), model(ids), atol=1e-6, rtol=1e-6)


def test_persistent_posterior_updates_only_during_training():
    torch.manual_seed(11)
    cfg = _small_bohning_config(bohning_carry_state=True)
    model = RatchetLM(cfg)
    ids = torch.randint(0, 19, (2, 8))
    targets = torch.randint(0, 19, (2, 8))
    model.train()
    before = model.bohning_b.clone()
    logits = model(ids, target_ids=targets)
    assert not torch.equal(before, model.bohning_b)
    loss = F.cross_entropy(logits.reshape(-1, 19), targets.reshape(-1))
    loss.backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    model.eval()
    before = model.bohning_b.clone()
    model(ids)
    assert torch.equal(before, model.bohning_b)


def test_bohning_rejects_invalid_configuration():
    with pytest.raises(ValueError, match="curvature"):
        _small_bohning_config(bohning_curvature=0.25)
    with pytest.raises(ValueError, match="tie"):
        _small_bohning_config(tie_embeddings=True)
