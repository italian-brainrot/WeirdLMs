import gc
import json
import sys
from pathlib import Path

import torch

from arc_lm.data import ByteTokenizer, JsonlIndex, PackedBatchStream
from weird_lms.transformer_train import split_indices

sys.path.insert(0, str(Path(__file__).resolve().parent))
from finetune import DATA, evaluate, load_extended


def main():
    device = torch.device("cuda")
    seq = 2048
    results = []
    index = JsonlIndex.build(DATA, cache_dir="data/.arc_cache")
    _, ei = split_indices(index.records, 1337, 256)
    stream = PackedBatchStream(
        index,
        ByteTokenizer(),
        batch_size=1,
        seq_len=seq,
        seed=1337 + 1000003,
        shuffle=True,
        indices=ei,
    )
    batches = [torch.from_numpy(stream.next_batch()).long() for _ in range(128)]
    entries = [
        ("transformer_initial", "transformer", "runs/transformer/tinybrain/final.pt"),
        ("ratchet_initial", "ratchet", "runs/ratchet/tinybrain-muon/final.pt"),
        (
            "transformer_final",
            "transformer",
            "runs/context-throughput/checkpoints-2048/transformer-seq2048.pt",
        ),
        (
            "ratchet_final",
            "ratchet",
            "runs/context-throughput/checkpoints-2048/ratchet-seq2048.pt",
        ),
    ]
    for name, kind, path in entries:
        print("EVAL", name, flush=True)
        m, _ = load_extended(kind, path, seq, 64)
        m.to(device)
        met = evaluate(m, batches, device)
        row = {
            "seq_len": seq,
            "name": name,
            "kind": kind,
            "checkpoint": path,
            "eval_batches": 128,
            "eval_batch_size": 1,
            "target_tokens": met["target_tokens"],
            "nll": met["nll"],
            "batch_nll": met["batch_nll"],
        }
        results.append(row)
        print(
            json.dumps({k: v for k, v in row.items() if k != "batch_nll"}), flush=True
        )
        del m
        gc.collect()
        torch.cuda.empty_cache()
    index.close()
    Path("runs/context-throughput/shared_eval_2048.json").write_text(
        json.dumps(results, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
