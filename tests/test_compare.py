import json

import torch

from weird_lms.compare import _btlm_training_records


def test_btlm_replay_covers_training_and_fixed_validation_records(tmp_path):
    data_path = tmp_path / "records.jsonl"
    with data_path.open("w", encoding="utf-8") as handle:
        for i in range(20):
            handle.write(json.dumps({"text": f"record {i}: abc ✓"}) + "\n")
    cache = tmp_path / "cache"
    checkpoint = tmp_path / "btlm.pt"
    args = {
        "data": str(data_path),
        "cache_dir": str(cache),
        "max_records": None,
        "seed": 7,
        "eval_records": 4,
        "steps": 2,
        "batch_size": 1,
        "seq_len": 8,
        "eval_batches": 1,
        "eval_batch_size": 1,
        "resume": None,
    }
    torch.save({
        "extra": {
            "step": 2,
            "args": args,
            "data_signature": {"path": str(data_path.resolve())},
        }
    }, checkpoint)

    used, metadata = _btlm_training_records(str(checkpoint), data_path.resolve(), str(cache))
    assert metadata["step"] == 2
    assert metadata["training_records_read"] > 0
    assert metadata["evaluation_records_read"] > 0
    # The train and evaluation record splits are disjoint.
    assert metadata["records_read"] == (
        metadata["training_records_read"] + metadata["evaluation_records_read"]
    )
    assert len(used) == metadata["records_read"]
