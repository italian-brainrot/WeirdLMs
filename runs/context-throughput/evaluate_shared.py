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
    results = []
    index = JsonlIndex.build(DATA, cache_dir="data/.arc_cache")
    _, eval_indices = split_indices(index.records, 1337, 256)
    for seq in [512, 1024]:
        stream = PackedBatchStream(
            index,
            ByteTokenizer(),
            batch_size=2,
            seq_len=seq,
            seed=1337 + 1000003,
            shuffle=True,
            indices=eval_indices,
        )
        batches = [torch.from_numpy(stream.next_batch()).long() for _ in range(128)]
        entries = [
            (
                "transformer_initial",
                "transformer",
                "runs/transformer/tinybrain/final.pt",
            ),
            ("ratchet_muon_initial", "ratchet", "runs/ratchet/tinybrain-muon/final.pt"),
            ("ratchet_adamw_initial", "ratchet", "runs/ratchet/tinybrain/final.pt"),
            (
                "transformer_final",
                "transformer",
                f"runs/context-throughput/checkpoints/transformer-seq{seq}.pt",
            ),
            (
                "ratchet_muon_final",
                "ratchet",
                f"runs/context-throughput/checkpoints/ratchet-seq{seq}.pt",
            ),
            (
                "ratchet_adamw_final",
                "ratchet",
                f"runs/context-throughput/adamw-checkpoints/ratchet-seq{seq}.pt",
            ),
        ]
        for name, kind, path in entries:
            print("EVAL", seq, name, flush=True)
            model, _payload = load_extended(kind, path, seq, 64)
            model.to(device)
            metrics = evaluate(model, batches, device)
            row = {
                "seq_len": seq,
                "name": name,
                "kind": kind,
                "checkpoint": path,
                "eval_batches": 128,
                "eval_batch_size": 2,
                "target_tokens": metrics["target_tokens"],
                "nll": metrics["nll"],
                "batch_nll": metrics["batch_nll"],
            }
            results.append(row)
            print(
                json.dumps({k: v for k, v in row.items() if k != "batch_nll"}),
                flush=True,
            )
            del model
            gc.collect()
            torch.cuda.empty_cache()
    index.close()
    Path("runs/context-throughput/shared_eval_all.json").write_text(
        json.dumps(results, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
