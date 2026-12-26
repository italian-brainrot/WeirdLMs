import json

import numpy as np
import torch
import torch.nn.functional as F

from weird_lms.transformer import (
    TransformerConfig,
    TransformerLM,
    load_model_checkpoint,
    save_model_checkpoint,
)
from weird_lms.transformer_train import (
    build_parser,
    evaluate,
    learning_rate,
    split_indices,
    train,
)


def small_config(**overrides):
    values = {
        "vocab_size": 19,
        "d_model": 8,
        "n_layers": 2,
        "n_heads": 2,
        "d_ff": 16,
        "max_seq_len": 12,
        "dropout": 0.0,
    }
    values.update(overrides)
    return TransformerConfig(**values)


def test_forward_shape_and_causality():
    torch.manual_seed(4)
    model = TransformerLM(small_config()).eval()
    ids = torch.randint(0, 19, (2, 8))
    logits = model(ids)
    assert logits.shape == (2, 8, 19)
    assert torch.isfinite(logits).all()

    changed = ids.clone()
    changed[:, 5:] = torch.randint(0, 19, (2, 3))
    # Positions before the changed suffix must not depend on future tokens.
    assert torch.allclose(model(ids)[:, :5], model(changed)[:, :5], atol=1e-6)
    prefix_logits = model(ids[:, :5])
    assert torch.allclose(logits[:, :5], prefix_logits, atol=1e-6)


def test_evaluate_uses_next_token_alignment(tmp_path):
    torch.manual_seed(8)
    model = TransformerLM(small_config())
    batches = [torch.randint(0, 19, (2, 6)) for _ in range(2)]
    result = evaluate(model, batches, "cpu", return_batches=True)
    expected = []
    for tokens in batches:
        logits = model(tokens[:, :-1])
        expected.append(float(F.cross_entropy(
            logits.reshape(-1, 19), tokens[:, 1:].reshape(-1)
        ).detach()))
    assert result["target_tokens"] == 20
    assert np.allclose(result["batch_nll"], expected)
    assert abs(result["nll"] - float(np.mean(expected))) < 1e-6


def test_checkpoint_roundtrip(tmp_path):
    torch.manual_seed(11)
    model = TransformerLM(small_config())
    path = tmp_path / "model.pt"
    save_model_checkpoint(path, model, step=7)
    loaded, payload = load_model_checkpoint(path)
    assert payload["step"] == 7
    ids = torch.randint(0, 19, (1, 5))
    assert torch.allclose(loaded(ids), model(ids), atol=1e-6)


def test_split_matches_arc_construction_and_learning_rate_schedule():
    train_indices, eval_indices = split_indices(10000, 1337, 256)
    assert len(eval_indices) == 256
    assert set(train_indices).isdisjoint(set(eval_indices))
    # This is the SeedSequence construction used by ARC-LM.
    expected = np.random.default_rng(np.random.SeedSequence([1337, 0xA2C])).permutation(10000)
    assert np.array_equal(eval_indices, expected[:256])

    args = build_parser().parse_args(["--steps", "11", "--warmup-steps", "2", "--lr", ".001", "--min-lr", ".0001"])
    assert learning_rate(0, args) == args.lr / 2
    assert learning_rate(1, args) == args.lr
    assert learning_rate(10, args) == args.min_lr
    assert 0 < learning_rate(5, args) < args.lr


def _write_records(path):
    with path.open("w", encoding="utf-8") as handle:
        for i in range(20):
            handle.write(json.dumps({"text": f"record {i}: abc ✓ " * 3}) + "\n")


def _smoke_args(data, output, extra=()):
    return build_parser().parse_args([
        "--data", str(data),
        "--cache-dir", str(output.parent / "cache"),
        "--output-dir", str(output),
        "--device", "cpu",
        "--steps", "1",
        "--batch-size", "1",
        "--seq-len", "8",
        "--eval-records", "4",
        "--eval-batches", "1",
        "--eval-batch-size", "1",
        "--eval-every", "1",
        "--checkpoint-every", "1",
        "--log-every", "1",
        "--d-model", "8",
        "--n-layers", "2",
        "--n-heads", "2",
        "--d-ff", "16",
        "--warmup-steps", "1",
        "--generate-tokens", "2",
        *extra,
    ])


def test_trainer_smoke_and_resume(tmp_path):
    data = tmp_path / "records.jsonl"
    _write_records(data)
    output = tmp_path / "run"
    summary = train(_smoke_args(data, output))
    assert summary["training"]["steps_completed"] == 1
    assert summary["model"]["parameters"] > 0
    assert (output / "final.pt").is_file()
    assert (output / "latest.pt").is_file()
    assert (output / "best.pt").is_file()
    assert (output / "evaluation.json").is_file()

    resumed = train(_smoke_args(data, output, [
        "--resume", str(output / "latest.pt"), "--steps", "2",
    ]))
    assert resumed["training"]["steps_completed"] == 2
    _model, payload = load_model_checkpoint(output / "final.pt")
    assert payload["step"] == 2
    assert payload["optimizer_state"]["state"]
