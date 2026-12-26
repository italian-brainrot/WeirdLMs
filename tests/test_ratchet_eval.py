import json

from weird_lms.ratchet import RatchetConfig, RatchetLM, save_model_checkpoint
from weird_lms.ratchet_eval import build_parser, evaluate


def test_repeated_ratchet_checkpoints_use_one_shared_stream(tmp_path):
    data = tmp_path / "records.jsonl"
    with data.open("w", encoding="utf-8") as handle:
        for i in range(20):
            handle.write(json.dumps({"text": f"record {i}: abc ✓ " * 3}) + "\n")

    paths = []
    for name, optimizer in (("run_a", "adamw"), ("run_b", "muon")):
        run_dir = tmp_path / name
        cfg = RatchetConfig(
            vocab_size=257,
            d_model=16,
            n_layers=2,
            n_heads=2,
            d_ff=32,
            max_seq_len=8,
            d_head=4,
            d_value=4,
            chunk_size=4,
            attn_every=2,
        )
        path = run_dir / "final.pt"
        save_model_checkpoint(
            path, RatchetLM(cfg), step=1, optimizer_name=optimizer,
            training_args={"optimizer": optimizer},
        )
        paths.append(path)

    output = tmp_path / "shared.json"
    args = build_parser().parse_args([
        "--ratchet-checkpoint", str(paths[0]),
        "--ratchet-checkpoint", str(paths[1]),
        "--data", str(data), "--cache-dir", str(tmp_path / "cache"),
        "--eval-records", "4", "--eval-batches", "2", "--eval-batch-size", "1",
        "--seq-len", "8", "--device", "cpu", "--output", str(output),
    ])
    result = evaluate(args)
    assert set(result["models"]) == {"run_a", "run_b"}
    assert result["models"]["run_a"]["optimizer"] == "adamw"
    assert result["models"]["run_b"]["optimizer"] == "muon"
    assert result["validation"]["target_tokens"] == 14
    assert all(
        model["metrics"]["target_tokens"] == 14
        for model in result["models"].values()
    )
    assert output.is_file()
