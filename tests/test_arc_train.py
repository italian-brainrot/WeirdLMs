import json

import pytest

from arc_lm.train import build_parser, train


def _run(tmp_path, data, output_dir, extra=()):
    args = build_parser().parse_args([
        "--data", str(data), "--cache-dir", str(tmp_path / "cache"),
        "--output-dir", str(output_dir), "--device", "cpu",
        "--batch-size", "1", "--seq-len", "8", "--seed", "1337",
        "--eval-records", "4", "--eval-batches", "1", "--eval-batch-size", "1",
        "--eval-every", "1", "--checkpoint-every", "1", "--log-every", "1",
        "--optimizer", "sgd", *extra,
    ])
    train(args)
    return json.loads((output_dir / "summary.json").read_text())


def test_resume_honors_explicit_update_overrides_and_inherits_omitted(tmp_path):
    data = tmp_path / "records.jsonl"
    with data.open("w", encoding="utf-8") as handle:
        for i in range(20):
            handle.write(json.dumps({"text": f"record {i}: " + "abc ✓ " * 12}) + "\n")

    fresh = _run(tmp_path, data, tmp_path / "fresh", [
        "--steps", "1", "--d-model", "4", "--n-layers", "2",
        "--free-sweeps", "2", "--nudge-sweeps", "1", "--beta", ".2",
    ])
    assert fresh["model"]["config"]["beta"] == 0.2

    resumed = _run(tmp_path, data, tmp_path / "resumed", [
        "--resume", str(tmp_path / "fresh" / "latest.pt"), "--steps", "2",
        "--beta", ".05", "--free-sweeps", "3", "--nudge-sweeps", "2",
        "--one-sided",
    ])
    config = resumed["model"]["config"]
    assert config["beta"] == 0.05
    assert config["free_sweeps"] == 3
    assert config["nudge_sweeps"] == 2
    assert config["two_sided"] is False
    assert resumed["args"]["beta"] == 0.05

    inherited = _run(tmp_path, data, tmp_path / "inherited", [
        "--resume", str(tmp_path / "resumed" / "latest.pt"), "--steps", "2",
    ])
    config = inherited["model"]["config"]
    assert config["beta"] == 0.05
    assert config["free_sweeps"] == 3
    assert config["nudge_sweeps"] == 2
    assert config["two_sided"] is False

    with pytest.raises(ValueError, match="d_model"):
        _run(tmp_path, data, tmp_path / "bad-shape", [
            "--resume", str(tmp_path / "fresh" / "latest.pt"), "--steps", "2",
            "--d-model", "8",
        ])
    with pytest.raises(ValueError, match="chunk"):
        _run(tmp_path, data, tmp_path / "bad-chunk", [
            "--resume", str(tmp_path / "fresh" / "latest.pt"), "--steps", "2",
            "--chunk", "16",
        ])
