import json
import os

import torch
import torch.nn.functional as F

from arc_lm.data import ByteTokenizer, JsonlIndex, PackedBatchStream
from weird_lms.ratchet import RatchetConfig, RatchetLM, conjugate_core_chunked
from weird_lms.transformer_train import split_indices

PATH = os.environ.get(
    "WEIRDLMS_DATA",
    "/run/media/qq/Ext2TB/Storage/models/huggingface/hub/datasets--exnivo--tinybrain-base/blobs/ac3bd9855d350266e0f6df78034fc910695a7fcd1f357ee3d7bab459e9169cda",
)
CKPT = "runs/ratchet/tinybrain-muon/final.pt"


def core_check():
    torch.manual_seed(44)
    device = torch.device("cuda")
    B, H, T, d, dv = 2, 4, 1024, 48, 48
    # Normalized features resemble the model's core keys.
    phi = torch.nn.functional.normalize(torch.randn(B, H, T, d, device=device), dim=-1)
    val = torch.randn(B, H, T, dv, device=device) * 0.1
    rho = torch.full((B, H, T), 0.95, device=device)
    P = torch.eye(d, device=device).expand(B, H, d, d).clone()
    b = torch.zeros(B, H, d, dv, device=device)
    results = {}
    ref = None
    for chunk in [32, 64, 128, 179, 256, 512, 1024]:
        try:
            with torch.no_grad():
                out, newP, newb = conjugate_core_chunked(
                    phi, val, rho, P.clone(), b.clone(), chunk, jitter=1e-4
                )
            if ref is None:
                ref = out
            results[str(chunk)] = {
                "finite": bool(torch.isfinite(out).all()),
                "max_abs_vs_32": float((out - ref).abs().max()),
                "rms_vs_32": float((out - ref).square().mean().sqrt()),
                "state_finite": bool(
                    torch.isfinite(newP).all() and torch.isfinite(newb).all()
                ),
            }
        except Exception as e:  # noqa: BLE001 - record numerical failures.
            results[str(chunk)] = {"error": repr(e)}
        torch.cuda.empty_cache()
    return results


def model_check():
    payload = torch.load(CKPT, map_location="cpu", weights_only=False)
    index = JsonlIndex.build(PATH, cache_dir="data/.arc_cache")
    _, eval_indices = split_indices(index.records, 1337, 32)
    stream = PackedBatchStream(
        index,
        ByteTokenizer(),
        batch_size=2,
        seq_len=1024,
        seed=1337 + 1000003,
        shuffle=True,
        indices=eval_indices,
    )
    ids = torch.from_numpy(stream.next_batch()).long().cuda()
    index.close()
    results = {}
    ref_logits = None
    for chunk in [32, 64, 128, 179, 256]:
        cfg = RatchetConfig(**payload["model_config"])
        cfg.max_seq_len = 1024
        cfg.chunk_size = chunk
        model = RatchetLM(cfg).cuda()
        model.load_state_dict(payload["model_state"])
        model.eval()
        with torch.no_grad():
            logits = model(ids[:, :-1])
            loss = F.cross_entropy(
                logits.reshape(-1, cfg.vocab_size), ids[:, 1:].reshape(-1)
            )
        if ref_logits is None:
            ref_logits = logits
        results[str(chunk)] = {
            "effective_chunk": model.blocks[0].mixer._chunk_size(0.95),
            "nll": float(loss),
            "max_abs_logits_vs_32": float((logits - ref_logits).abs().max()),
            "mean_abs_logits_vs_32": float((logits - ref_logits).abs().mean()),
            "finite": bool(torch.isfinite(logits).all()),
        }
        del model, logits
        torch.cuda.empty_cache()
    return {"nll_by_chunk": results, "input_shape": list(ids.shape)}


def main():
    out = {"core": core_check(), "model": model_check()}
    print(json.dumps(out, indent=2), flush=True)
    with open("runs/context-throughput/chunk_audit.json", "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
