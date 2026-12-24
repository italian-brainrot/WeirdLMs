import json

import numpy as np

from weird_lms.data import TinyBrainData


def test_tinybrain_offsets_packing_and_disjoint_split(tmp_path):
    path = tmp_path / "tinybrain_pretrain.jsonl"
    with path.open("w", encoding="utf-8") as f:
        for i in range(20):
            f.write(json.dumps({"text": f"record {i}: " + "abc\n" * (i % 4 + 1)}) + "\n")
    cache = tmp_path / "cache"
    data = TinyBrainData(str(path), str(cache), eval_records=4, seed=7)
    try:
        assert data.records == 20
        assert set(data.train_indices).isdisjoint(set(data.eval_indices))
        rng = np.random.default_rng(3)
        batch = data.training_batch(2, 32, rng)
        assert batch.shape == (2, 32)
        assert batch.dtype == np.int64
        assert batch.min() >= 0 and batch.max() <= 256
        assert 256 in batch  # EOS is packed at record boundaries
        first = data.fixed_eval_batches(2, 2, 32, seed=7)
        second = data.fixed_eval_batches(2, 2, 32, seed=7)
        assert all(np.array_equal(a, b) for a, b in zip(first, second))
    finally:
        data.close()
    # A second reader reuses the offset cache and produces the same split.
    reopened = TinyBrainData(str(path), str(cache), eval_records=4, seed=7)
    try:
        assert reopened.records == 20
        assert np.array_equal(reopened.train_indices, data.train_indices)
    finally:
        reopened.close()
