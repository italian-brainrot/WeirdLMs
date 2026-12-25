import json

import numpy as np

from arc_lm.data import ByteTokenizer, JsonlIndex, PackedBatchStream


def test_byte_tokenizer_roundtrip_and_eos():
    tokenizer = ByteTokenizer()
    text = " ARC ✓\n"
    encoded = tokenizer.encode(text)
    assert encoded.dtype == np.uint16
    assert encoded[-1] == tokenizer.eos_token_id
    assert tokenizer.decode(encoded) == text
    assert tokenizer.decode([1, 2, tokenizer.eos_token_id, 3]) == "\x01\x02"


def test_index_and_packed_stream_resume(tmp_path):
    path = tmp_path / "records.jsonl"
    with path.open("w", encoding="utf-8") as handle:
        for i in range(20):
            handle.write(json.dumps({"text": f"record {i}: " + "abc ✓ " * 8}) + "\n")
    index = JsonlIndex.build(path, cache_dir=tmp_path / "cache")
    assert index.records == 20
    # A second build should reuse the valid on-disk index.
    assert JsonlIndex.build(path, cache_dir=tmp_path / "cache").records == 20

    tokenizer = ByteTokenizer()
    kwargs = {"batch_size": 2, "seq_len": 16, "seed": 7, "indices": np.arange(20)}
    stream = PackedBatchStream(index, tokenizer, **kwargs)
    first = stream.next_batch()
    assert first.shape == (2, 16)
    state = stream.state_dict()
    expected = stream.next_batch()

    restored = PackedBatchStream(index, tokenizer, **kwargs)
    restored.load_state_dict(state)
    actual = restored.next_batch()
    np.testing.assert_array_equal(actual, expected)
    assert restored.state_dict()["position"] == stream.state_dict()["position"]
    index.close()
