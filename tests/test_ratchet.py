import json

import pytest
import torch

from weird_lms.ratchet import (
    RatchetConfig,
    RatchetLM,
    conjugate_core_chunked,
    conjugate_core_step,
    load_model_checkpoint,
    save_model_checkpoint,
)
from weird_lms.ratchet_train import build_parser, train


def small_config(**overrides):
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
        "dropout": 0.0,
    }
    values.update(overrides)
    return RatchetConfig(**values)


def _stream_reference(phi, val, rho, P, b):
    outputs = []
    variances = []
    for t in range(phi.shape[2]):
        out, var, P, b = conjugate_core_step(
            phi[:, :, t], val[:, :, t], rho[:, :, t], P, b, jitter=1e-12
        )
        outputs.append(out)
        variances.append(var)
    return torch.stack(outputs, dim=2), torch.stack(variances, dim=2), P, b


@pytest.mark.parametrize("gated", [False, True])
@pytest.mark.parametrize("chunk_size", [1, 4, 20])
def test_chunked_core_matches_literal_stream(gated, chunk_size):
    torch.manual_seed(10 + chunk_size + int(gated))
    B, H, T, d, dv = 2, 2, 11, 3, 2
    phi = torch.randn(B, H, T, d, dtype=torch.float64)
    val = torch.randn(B, H, T, dv, dtype=torch.float64)
    rho = (
        torch.rand(B, H, T, dtype=torch.float64) * 0.35 + 0.65
        if gated else torch.ones(B, H, T, dtype=torch.float64)
    )
    # A non-diagonal SPD prior catches accidental assumptions about identity
    # precision matrices and tests carried state across chunk boundaries.
    A = torch.randn(B, H, d, d, dtype=torch.float64) * 0.2
    P = A @ A.transpose(-1, -2) + 1.3 * torch.eye(d, dtype=torch.float64)
    b = torch.randn(B, H, d, dv, dtype=torch.float64)
    expected = _stream_reference(phi, val, rho, P.clone(), b.clone())
    out, var, info, new_P, new_b = conjugate_core_chunked(
        phi, val, rho, P.clone(), b.clone(), chunk_size,
        jitter=1e-12, return_var=True, return_info=True,
    )
    torch.testing.assert_close(out, expected[0], atol=3e-7, rtol=3e-7)
    torch.testing.assert_close(var, expected[1], atol=3e-7, rtol=3e-7)
    torch.testing.assert_close(new_P, expected[2], atol=3e-7, rtol=3e-7)
    torch.testing.assert_close(new_b, expected[3], atol=3e-7, rtol=3e-7)
    expected_info = 0.5 * torch.log1p(expected[1] / rho).sum(-1)
    torch.testing.assert_close(info, expected_info, atol=3e-7, rtol=3e-7)
    assert info.shape == (B, H)
    assert torch.isfinite(info).all()
    assert (info >= 0).all()


def test_chunked_core_is_causal_and_has_finite_gradients():
    torch.manual_seed(22)
    B, H, T, d, dv = 1, 2, 9, 4, 3
    phi = torch.randn(B, H, T, d, dtype=torch.float64, requires_grad=True)
    val = torch.randn(B, H, T, dv, dtype=torch.float64, requires_grad=True)
    rho = torch.full((B, H, T), 0.9, dtype=torch.float64)
    P = torch.eye(d, dtype=torch.float64).expand(B, H, d, d).clone()
    b = torch.zeros(B, H, d, dv, dtype=torch.float64)
    out, new_P, new_b = conjugate_core_chunked(phi, val, rho, P, b, 4, jitter=1e-12)
    changed = phi.detach().clone()
    changed[:, :, 6:] += 3.0
    changed_out, _, _ = conjugate_core_chunked(
        changed, val.detach(), rho, P, b, 4, jitter=1e-12
    )
    torch.testing.assert_close(out[:, :, :6], changed_out[:, :, :6], atol=1e-8, rtol=1e-8)
    (out.square().mean() + new_P.square().mean() + new_b.square().mean()).backward()
    assert torch.isfinite(phi.grad).all()
    assert torch.isfinite(val.grad).all()


def test_forward_causality_aux_and_uncertainty_gate():
    torch.manual_seed(4)
    cfg = small_config(n_banks=2, use_uncertainty_gate=True, bank_rho_min=(0.95, 0.90))
    model = RatchetLM(cfg).eval()
    ids = torch.randint(0, cfg.vocab_size, (2, 8))
    logits = model(ids)
    assert logits.shape == (2, 8, cfg.vocab_size)
    assert torch.isfinite(logits).all()
    changed = ids.clone()
    changed[:, 5:] = torch.randint(0, cfg.vocab_size, (2, 3))
    torch.testing.assert_close(logits[:, :5], model(changed)[:, :5], atol=2e-5, rtol=2e-5)
    aux_logits, aux = model(ids, return_aux=True)
    torch.testing.assert_close(logits, aux_logits, atol=2e-5, rtol=2e-5)
    assert len(aux["blocks"]) == 1
    variance = aux["blocks"][0]["variance"]
    information = aux["blocks"][0]["information"]
    assert variance.shape == (2, cfg.n_heads, 8)
    assert information.shape == (2, cfg.n_heads)
    assert torch.isfinite(variance).all() and (variance >= 0).all()
    assert torch.isfinite(information).all()


def test_checkpoint_roundtrip(tmp_path):
    torch.manual_seed(8)
    model = RatchetLM(small_config())
    path = tmp_path / "ratchet.pt"
    save_model_checkpoint(path, model, step=7)
    loaded, payload = load_model_checkpoint(path)
    assert payload["architecture"] == "ratchet"
    assert payload["step"] == 7
    ids = torch.randint(0, 19, (1, 5))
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
        "--lr", ".001", "--min-lr", ".0001", "--generate-tokens", "2", *extra,
    ])


def test_trainer_smoke_and_resume(tmp_path):
    data = tmp_path / "records.jsonl"
    _write_records(data)
    output = tmp_path / "run"
    summary = train(_smoke_args(data, output))
    assert summary["status"] == "complete"
    assert summary["model"]["architecture"] == "ratchet"
    assert summary["training"]["steps_completed"] == 1
    assert (output / "final.pt").is_file()
    assert (output / "evaluation.json").is_file()

    resumed = train(_smoke_args(data, output, [
        "--resume", str(output / "latest.pt"), "--steps", "2",
    ]))
    assert resumed["training"]["steps_completed"] == 2
    assert resumed["model"]["config"]["chunk_size"] == 4
    _model, payload = load_model_checkpoint(output / "final.pt")
    assert payload["step"] == 2
    assert payload["optimizer_state"]["state"]


def test_muon_trainer_smoke_and_resume(tmp_path):
    data = tmp_path / "records.jsonl"
    _write_records(data)
    output = tmp_path / "muon_run"
    muon_args = [
        "--optimizer", "muon", "--muon-lr", ".01", "--muon-min-lr", ".001",
        "--muon-weight-decay", "0", "--muon-ns-steps", "3",
    ]
    summary = train(_smoke_args(data, output, muon_args))
    assert summary["status"] == "complete"
    assert summary["training"]["optimizer"] == "muon"
    assert summary["training"]["steps_completed"] == 1
    _model, payload = load_model_checkpoint(output / "final.pt")
    assert payload["optimizer_name"] == "muon"
    assert payload["optimizer_state"]["state"]

    resumed = train(_smoke_args(data, output, [
        "--resume", str(output / "latest.pt"), "--steps", "2", *muon_args,
    ]))
    assert resumed["training"]["steps_completed"] == 2
    resumed_model, payload = load_model_checkpoint(output / "final.pt")
    assert payload["step"] == 2
    assert payload["optimizer_name"] == "muon"

    # A resumed run must reproduce an uninterrupted run, including both Muon
    # momentum and auxiliary Adam moments, rather than just advance the step.
    reference = tmp_path / "muon_reference"
    train(_smoke_args(data, reference, [*muon_args, "--steps", "2"]))
    reference_model, _ = load_model_checkpoint(reference / "final.pt")
    for name, value in resumed_model.state_dict().items():
        torch.testing.assert_close(value, reference_model.state_dict()[name])


def test_resume_rejects_optimizer_mismatch(tmp_path):
    data = tmp_path / "records.jsonl"
    _write_records(data)
    output = tmp_path / "adam_run"
    train(_smoke_args(data, output))
    with pytest.raises(ValueError, match="checkpoint uses"):
        train(_smoke_args(data, output, [
            "--resume", str(output / "latest.pt"), "--steps", "2",
            "--optimizer", "muon",
        ]))


def test_bohning_trainer_smoke_and_resume(tmp_path):
    data = tmp_path / "records.jsonl"
    _write_records(data)
    output = tmp_path / "bohning_run"
    extra = [
        "--bohning-output", "--bohning-chunk-size", "4",
        "--bohning-passes", "2", "--bohning-detach-chunks",
    ]
    summary = train(_smoke_args(data, output, extra))
    assert summary["status"] == "complete"
    assert summary["model"]["config"]["bohning_output"] is True
    assert summary["training"]["steps_completed"] == 1
    resumed = train(_smoke_args(data, output, [
        "--resume", str(output / "latest.pt"), "--steps", "2", *extra,
    ]))
    assert resumed["training"]["steps_completed"] == 2
    model, payload = load_model_checkpoint(output / "final.pt")
    assert payload["model_config"]["bohning_chunk_size"] == 4
    assert not model.head.weight.requires_grad

    # The carried precision and natural mean are part of the training state.
    # A resumed run must reproduce an uninterrupted run, not merely load the
    # final weights and advance the step counter.
    reference = tmp_path / "bohning_reference"
    train(_smoke_args(data, reference, [*extra, "--steps", "2"]))
    reference_model, _ = load_model_checkpoint(reference / "final.pt")
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, reference_model.state_dict()[name])


def test_invalid_decay_floor_is_rejected():
    with pytest.raises(ValueError, match="decay floors"):
        small_config(bank_rho_min=(0.0,))
