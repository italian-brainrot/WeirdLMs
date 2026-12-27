import json
import math

import pytest
import torch

from weird_lms.ratchet import (
    RatchetConfig,
    RatchetLM,
    bocpd_core_chunked,
    conjugate_core_chunked,
    conjugate_core_step,
    load_model_checkpoint,
    save_model_checkpoint,
)
from weird_lms.ratchet_train import build_parser, train


def _reference_bocpd(phi, val, rho, P, b, weights, chunk_size, hazard, noise_var):
    """Literal chunk-level BOCPD reference using the streaming core step."""
    B, H, T, d = phi.shape
    dv = val.shape[-1]
    R = P.shape[2]
    dtype = torch.float64
    phi, val, rho, P, b, weights = (
        tensor.to(dtype) for tensor in (phi, val, rho, P, b, weights)
    )
    prior_P = P[:, :, :1].clone()
    prior_b = b[:, :, :1].clone()
    outputs, variances, weight_history = [], [], []
    change_history, run_length_history = [], []
    run_lengths = torch.arange(R, dtype=dtype)

    for start in range(0, T, chunk_size):
        end = min(start + chunk_size, T)
        C = end - start
        updated_P = P.clone()
        updated_b = b.clone()
        predictions, predictive_variances = [], []
        for t in range(start, end):
            token_predictions, token_variances = [], []
            for r in range(R):
                out, var, updated_P[:, :, r], updated_b[:, :, r] = conjugate_core_step(
                    phi[:, :, t], val[:, :, t], rho[:, :, t],
                    updated_P[:, :, r], updated_b[:, :, r], jitter=1e-12,
                )
                token_predictions.append(out)
                token_variances.append(var)
            predictions.append(torch.stack(token_predictions, dim=2))
            predictive_variances.append(torch.stack(token_variances, dim=2))
        out_r = torch.stack(predictions, dim=3)  # B,H,R,C,dv
        var_r = torch.stack(predictive_variances, dim=3)  # B,H,R,C
        mixed = (weights[..., None, None] * out_r).sum(dim=2)
        outputs.append(mixed)
        within = (weights.unsqueeze(-1) * var_r).sum(dim=2)
        between = (
            (out_r - mixed.unsqueeze(2)).square().mean(-1)
            * weights.unsqueeze(-1)
        ).sum(dim=2)
        variances.append((within + between).clamp_min(0.0))
        weight_history.append(weights.unsqueeze(2).expand(B, H, C, R))
        run_length_history.append(
            (weights * run_lengths).sum(-1).unsqueeze(2).expand(B, H, C)
        )

        target = val[:, :, start:end].unsqueeze(2)
        residual = target - out_r
        predictive_var = (var_r + noise_var).clamp_min(1e-30)
        log_likelihood = -0.5 * (
            residual.square() / predictive_var.unsqueeze(-1)
            + torch.log(predictive_var).unsqueeze(-1)
            + math.log(2.0 * math.pi)
        ).sum(dim=(-1, -2))
        log_weights = torch.where(
            weights > 0, weights.log(), torch.full_like(weights, -float("inf"))
        )
        posterior = torch.softmax(log_weights + log_likelihood, dim=-1)
        if R == 1:
            P, b, weights = updated_P, updated_b, posterior
            change_probability = torch.zeros_like(posterior[..., 0])
        else:
            hazards = torch.full((R,), hazard, dtype=dtype)
            hazards[-1] = 1.0
            change_mass = (posterior * hazards).sum(dim=-1, keepdim=True)
            growth = posterior * (1.0 - hazards)
            weights = torch.cat((change_mass, growth[..., :-1]), dim=-1)
            weights = weights / weights.sum(dim=-1, keepdim=True)
            P = torch.cat((prior_P, updated_P[:, :, :-1]), dim=2)
            b = torch.cat((prior_b, updated_b[:, :, :-1]), dim=2)
            change_probability = weights[..., 0]
        change_history.append(change_probability.unsqueeze(2).expand(B, H, C))

    return {
        "out": torch.cat(outputs, dim=2),
        "variance": torch.cat(variances, dim=2),
        "regime_weights": torch.cat(weight_history, dim=2),
        "change_probability": torch.cat(change_history, dim=2),
        "expected_run_length": torch.cat(run_length_history, dim=2),
        "P": P,
        "b": b,
        "weights": weights,
    }


def _inputs(dtype=torch.float64):
    torch.manual_seed(42)
    B, H, T, d, dv, R = 1, 2, 7, 3, 2, 3
    phi = torch.randn(B, H, T, d, dtype=dtype)
    val = torch.randn(B, H, T, dv, dtype=dtype)
    rho = torch.rand(B, H, T, dtype=dtype) * 0.3 + 0.7
    A = torch.randn(B, H, R, d, d, dtype=dtype) * 0.1
    P = A @ A.transpose(-1, -2) + 1.2 * torch.eye(d, dtype=dtype)
    b = torch.randn(B, H, R, d, dv, dtype=dtype)
    weights = torch.zeros(B, H, R, dtype=dtype)
    weights[..., 0] = 1.0
    return phi, val, rho, P, b, weights


def test_single_bocpd_hypothesis_is_original_core():
    phi, val, rho, P, b, _ = _inputs()
    P = P[:, :, :1].clone()
    b = b[:, :, :1].clone()
    weights = torch.ones_like(P[:, :, :, 0, 0])
    for chunk_size in (1, 4, 20):
        expected = conjugate_core_chunked(
            phi, val, rho, P[:, :, 0], b[:, :, 0], chunk_size,
            jitter=1e-12, return_var=True, return_info=True,
        )
        out, aux, new_P, new_b, new_weights = bocpd_core_chunked(
            phi, val, rho, P, b, weights, chunk_size, jitter=1e-12,
            hazard=0.2, noise_var=0.5,
            prior_P=P, prior_b=b,
        )
        torch.testing.assert_close(out, expected[0], atol=2e-11, rtol=2e-11)
        torch.testing.assert_close(aux["variance"], expected[1], atol=2e-11, rtol=2e-11)
        torch.testing.assert_close(aux["information"], expected[2], atol=2e-11, rtol=2e-11)
        torch.testing.assert_close(new_P[:, :, 0], expected[3], atol=2e-11, rtol=2e-11)
        torch.testing.assert_close(new_b[:, :, 0], expected[4], atol=2e-11, rtol=2e-11)
        torch.testing.assert_close(new_weights, torch.ones_like(new_weights))


@pytest.mark.parametrize("chunk_size", [1, 2, 4, 20])
def test_bocpd_matches_literal_stream(chunk_size):
    phi, val, rho, P, b, weights = _inputs()
    out, aux, new_P, new_b, new_weights = bocpd_core_chunked(
        phi, val, rho, P.clone(), b.clone(), weights.clone(), chunk_size,
        jitter=1e-12, hazard=0.2, noise_var=0.5,
        prior_P=P[:, :, :1], prior_b=b[:, :, :1],
    )
    expected = _reference_bocpd(
        phi, val, rho, P.clone(), b.clone(), weights.clone(), chunk_size,
        hazard=0.2, noise_var=0.5,
    )
    torch.testing.assert_close(out, expected["out"], atol=3e-9, rtol=3e-9)
    torch.testing.assert_close(aux["variance"], expected["variance"], atol=3e-9, rtol=3e-9)
    torch.testing.assert_close(
        aux["regime_weights"], expected["regime_weights"], atol=3e-9, rtol=3e-9
    )
    torch.testing.assert_close(
        aux["change_probability"], expected["change_probability"], atol=3e-9, rtol=3e-9
    )
    torch.testing.assert_close(
        aux["expected_run_length"], expected["expected_run_length"], atol=3e-9, rtol=3e-9
    )
    torch.testing.assert_close(new_P, expected["P"], atol=3e-9, rtol=3e-9)
    torch.testing.assert_close(new_b, expected["b"], atol=3e-9, rtol=3e-9)
    torch.testing.assert_close(new_weights, expected["weights"], atol=3e-9, rtol=3e-9)
    torch.testing.assert_close(new_weights.sum(-1), torch.ones_like(new_weights.sum(-1)))


@pytest.mark.parametrize("detach_weights", [True, False])
def test_bocpd_causality_and_finite_gradients(detach_weights):
    phi, val, rho, P, b, weights = _inputs(dtype=torch.float32)
    phi.requires_grad_()
    val.requires_grad_()
    out, aux, _, _, _ = bocpd_core_chunked(
        phi, val, rho, P, b, weights, 3, jitter=1e-6,
        hazard=0.2, noise_var=0.5, detach_weights=detach_weights,
        prior_P=P[:, :, :1], prior_b=b[:, :, :1],
    )
    changed_phi = phi.detach().clone()
    changed_val = val.detach().clone()
    changed_phi[:, :, 5:] += 2.0
    changed_val[:, :, 5:] -= 3.0
    changed, _, _, _, _ = bocpd_core_chunked(
        changed_phi, changed_val, rho, P, b, weights, 3, jitter=1e-6,
        hazard=0.2, noise_var=0.5, detach_weights=detach_weights,
        prior_P=P[:, :, :1], prior_b=b[:, :, :1],
    )
    torch.testing.assert_close(out[:, :, :5], changed[:, :, :5], atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(
        aux["regime_weights"].sum(-1), torch.ones_like(aux["regime_weights"][..., 0]),
        atol=1e-6, rtol=1e-6,
    )
    (out.square().mean() + aux["variance"].mean()).backward()
    assert torch.isfinite(phi.grad).all()
    assert torch.isfinite(val.grad).all()


def _small_config(**overrides):
    values = dict(
        vocab_size=19, d_model=16, n_layers=2, n_heads=2, d_ff=32,
        max_seq_len=12, d_head=4, d_value=4, chunk_size=4, attn_every=2,
        bocpd_regimes=3, bocpd_chunk_size=2, bocpd_hazard=0.2,
        bocpd_noise_var=0.5,
    )
    values.update(overrides)
    return RatchetConfig(**values)


def test_bocpd_model_aux_and_checkpoint(tmp_path):
    torch.manual_seed(4)
    model = RatchetLM(_small_config(use_uncertainty_gate=True)).eval()
    ids = torch.randint(0, 19, (2, 8))
    logits, aux = model(ids, return_aux=True)
    torch.testing.assert_close(logits, model(ids), atol=1e-6, rtol=1e-6)
    assert logits.shape == (2, 8, 19)
    assert torch.isfinite(logits).all()
    block_aux = aux["blocks"][0]
    assert block_aux["variance"].shape == (2, 2, 8)
    assert block_aux["information"].shape == (2, 2)
    assert block_aux["bocpd"][0]["regime_weights"].shape == (2, 2, 8, 3)
    changed = ids.clone()
    changed[:, 5:] = torch.randint(0, 19, (2, 3))
    torch.testing.assert_close(logits[:, :5], model(changed)[:, :5], atol=2e-5, rtol=2e-5)
    path = tmp_path / "bocpd.pt"
    save_model_checkpoint(path, model, step=3)
    loaded, payload = load_model_checkpoint(path)
    assert payload["model_config"]["bocpd_regimes"] == 3
    torch.testing.assert_close(loaded(ids), model(ids), atol=1e-6, rtol=1e-6)


def _write_records(path):
    with path.open("w", encoding="utf-8") as handle:
        for i in range(20):
            handle.write(json.dumps({"text": f"record {i}: abc ✓ " * 3}) + "\n")


def _smoke_args(data, output, extra=()):
    return build_parser().parse_args([
        "--data", str(data), "--cache-dir", str(output.parent / "cache"),
        "--output-dir", str(output), "--device", "cpu", "--steps", "1",
        "--batch-size", "1", "--seq-len", "8", "--eval-records", "4",
        "--eval-batches", "1", "--eval-batch-size", "1", "--eval-every", "1",
        "--checkpoint-every", "1", "--log-every", "1", "--d-model", "16",
        "--n-layers", "2", "--n-heads", "2", "--d-ff", "32", "--d-head", "4",
        "--d-value", "4", "--chunk-size", "4", "--warmup-steps", "1",
        "--lr", ".001", "--min-lr", ".0001", "--generate-tokens", "2",
        "--bocpd-regimes", "2", "--bocpd-chunk-size", "2",
        "--bocpd-hazard", ".2", "--bocpd-noise-var", ".5", *extra,
    ])


def test_bocpd_trainer_smoke_and_resume(tmp_path):
    data = tmp_path / "records.jsonl"
    _write_records(data)
    output = tmp_path / "run"
    summary = train(_smoke_args(data, output))
    assert summary["status"] == "complete"
    assert summary["model"]["config"]["bocpd_regimes"] == 2
    assert summary["training"]["steps_completed"] == 1
    resumed = train(_smoke_args(data, output, [
        "--resume", str(output / "latest.pt"), "--steps", "2",
    ]))
    assert resumed["training"]["steps_completed"] == 2
    _model, payload = load_model_checkpoint(output / "final.pt")
    assert payload["step"] == 2
    assert payload["model_config"]["bocpd_chunk_size"] == 2
