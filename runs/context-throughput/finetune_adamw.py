import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from finetune import TRANSFORMER, run_one


def main():
    device = torch.device("cuda")
    results = []
    for seq in [512, 1024]:
        for kind, path in [
            ("transformer", TRANSFORMER),
            ("ratchet", "runs/ratchet/tinybrain/final.pt"),
        ]:
            print("START ADAMW", kind, seq, flush=True)
            t = time.perf_counter()
            r = run_one(
                kind,
                path,
                seq,
                2000,
                8,
                32,
                2,
                device,
                "runs/context-throughput/adamw-checkpoints",
                64,
                "adamw",
                False,
            )
            r["wall_sec"] = time.perf_counter() - t
            results.append(r)
            Path("runs/context-throughput/adamw_finetune.json").write_text(
                json.dumps(results, indent=2) + "\n"
            )
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
