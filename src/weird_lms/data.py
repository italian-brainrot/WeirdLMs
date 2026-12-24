"""TinyBrain JSONL indexing and deterministic byte-level batches.

The full TinyBrain file is about 8 GB and contains millions of JSON records.  We
index byte offsets once, then seek to records instead of loading the dataset
into memory.  Training and validation use disjoint record sets.  A sequence is
made by concatenating UTF-8 bytes and EOS (id 256) from records in a shuffled
record order; this keeps short records useful without padding most sequences.
"""
from __future__ import annotations

import json
import os
from array import array
from pathlib import Path
from typing import Optional

import numpy as np

TINYBRAIN_ID = "exnivo/tinybrain-base"
TINYBRAIN_FILENAME = "tinybrain_pretrain.jsonl"


def resolve_tinybrain_path(explicit: Optional[str] = None) -> Path:
    """Resolve a local JSONL path without contacting the network."""
    if explicit:
        p = Path(explicit).expanduser()
        if p.is_dir():
            p = p / TINYBRAIN_FILENAME
        if not p.is_file():
            raise FileNotFoundError(f"TinyBrain JSONL not found: {p}")
        return p.resolve()
    env = os.environ.get("TINYBRAIN_PATH")
    if env:
        return resolve_tinybrain_path(env)
    hf_home = Path(os.environ.get("HF_HOME", "~/.cache/huggingface")).expanduser()
    root = hf_home / "hub" / "datasets--exnivo--tinybrain-base"
    snapshots = sorted((root / "snapshots").glob(f"*/{TINYBRAIN_FILENAME}"))
    if snapshots:
        return snapshots[-1].resolve()
    raise FileNotFoundError(
        "Could not find exnivo/tinybrain-base locally. Pass --data "
        "/path/to/tinybrain_pretrain.jsonl or set TINYBRAIN_PATH."
    )


class TinyBrainData:
    """Memory-mapped-offset access to a TinyBrain JSONL file.

    Parameters
    ----------
    path:
        JSONL file or a directory containing ``tinybrain_pretrain.jsonl``.
    cache_dir:
        Writable directory for the offset index.  The source dataset is never
        modified.
    max_records:
        Optional prefix limit, useful for smoke tests and small experiments.
    rebuild_index:
        Rebuild the offset cache even if its metadata matches.
    seed / eval_records:
        Deterministic disjoint record split.
    """

    def __init__(
        self,
        path: Optional[str] = None,
        cache_dir: Optional[str] = None,
        *,
        max_records: Optional[int] = None,
        rebuild_index: bool = False,
        seed: int = 1337,
        eval_records: int = 256,
    ):
        self.path = resolve_tinybrain_path(path)
        self.cache_dir = Path(cache_dir or (Path(__file__).resolve().parents[2] / "data" / ".btlm_cache"))
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.max_records = max_records
        if max_records is not None and max_records < 2:
            raise ValueError("max_records must be at least 2")
        self.seed = int(seed)
        self.eval_records = int(eval_records)
        if self.eval_records < 1:
            raise ValueError("eval_records must be positive")
        self.eos_id = 256
        self.vocab_size = 257
        self._index_name = f"tinybrain_offsets_{max_records if max_records is not None else 'all'}.npz"
        self.index_path = self.cache_dir / self._index_name
        self._meta = self._load_or_build_index(rebuild_index)
        self.records = int(self._meta["records"])
        if self.records < 2:
            raise ValueError("at least two JSONL records are needed for a disjoint split")
        with np.load(self.index_path, allow_pickle=False) as z:
            self.offsets = z["offsets"].copy()
            self.lengths = z["lengths"].copy()
        self._file = self.path.open("rb", buffering=1024 * 1024)
        self._make_split()

    def _source_meta(self) -> dict:
        stat = self.path.stat()
        return {
            "path": str(self.path),
            "size_bytes": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
            "max_records": self.max_records,
        }

    def _load_or_build_index(self, rebuild: bool) -> dict:
        source = self._source_meta()
        if not rebuild and self.index_path.is_file():
            try:
                with np.load(self.index_path, allow_pickle=False) as z:
                    meta = json.loads(str(z["metadata"]))
                if all(meta.get(k) == v for k, v in source.items()):
                    return meta
            except (OSError, ValueError, KeyError, json.JSONDecodeError):
                pass
        return self._build_index(source)

    def _build_index(self, source: dict) -> dict:
        offsets = array("Q")
        lengths = array("Q")
        with self.path.open("rb", buffering=1024 * 1024) as f:
            while self.max_records is None or len(offsets) < self.max_records:
                offset = f.tell()
                line = f.readline()
                if not line:
                    break
                if not line.strip():
                    continue
                offsets.append(offset)
                lengths.append(len(line))
        if len(offsets) < 2:
            raise ValueError("TinyBrain index contains fewer than two records")
        meta = dict(source)
        meta.update({"records": len(offsets), "format": "btlm-jsonl-offsets-v1"})
        # frombuffer avoids a large temporary Python list of NumPy scalars;
        # copy makes the arrays independent of the temporary array objects.
        off_np = np.frombuffer(offsets, dtype=np.uint64).copy()
        len_np = np.frombuffer(lengths, dtype=np.uint64).copy()
        tmp = self.index_path.with_suffix(".tmp.npz")
        np.savez(tmp, offsets=off_np, lengths=len_np, metadata=np.array(json.dumps(meta)))
        tmp.replace(self.index_path)
        return meta

    def _make_split(self) -> None:
        rng = np.random.default_rng(self.seed)
        permutation = rng.permutation(self.records)
        # Keep at least one training record.  Normal runs have millions.
        n_eval = min(self.eval_records, self.records - 1)
        self.eval_indices = permutation[:n_eval]
        self.train_indices = permutation[n_eval:]
        self.split = {
            "seed": self.seed,
            "train_records": int(self.train_indices.size),
            "eval_records": int(self.eval_indices.size),
        }

    def _record_array(self, index: int) -> np.ndarray:
        self._file.seek(int(self.offsets[index]))
        line = self._file.read(int(self.lengths[index]))
        obj = json.loads(line)
        text = obj["text"] if isinstance(obj, dict) else str(obj)
        raw = np.frombuffer(text.encode("utf-8"), dtype=np.uint8).astype(np.int64)
        if raw.size:
            return np.concatenate([raw, np.array([self.eos_id], dtype=np.int64)])
        return np.array([self.eos_id], dtype=np.int64)

    def _sequence(self, start: int, order: np.ndarray, seq_len: int) -> np.ndarray:
        """Pack records cyclically from a shuffled order into one sequence."""
        if len(order) == 0:
            raise ValueError("cannot draw from an empty record split")
        chunks = []
        total = 0
        pos = int(start) % len(order)
        # The cap only matters for pathological all-empty records.  Empty
        # records still contribute EOS, so normally one or two iterations pass.
        for _ in range(max(1, min(len(order) * 2, 10000))):
            chunk = self._record_array(int(order[pos % len(order)]))
            chunks.append(chunk)
            total += chunk.size
            pos += 1
            if total >= seq_len:
                break
        if total < seq_len:
            chunks.append(np.full(seq_len - total, self.eos_id, dtype=np.int64))
            total = seq_len
        return np.concatenate(chunks)[:seq_len]

    def batch(
        self,
        order: np.ndarray,
        batch_size: int,
        seq_len: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        starts = rng.integers(0, len(order), size=batch_size)
        return np.stack([self._sequence(int(s), order, seq_len) for s in starts])

    def training_batch(
        self, batch_size: int, seq_len: int, rng: np.random.Generator
    ) -> np.ndarray:
        return self.batch(self.train_indices, batch_size, seq_len, rng)

    def fixed_eval_batches(
        self, batches: int, batch_size: int, seq_len: int, seed: int = 991
    ) -> list[np.ndarray]:
        """Materialize a small, fixed validation set for comparable metrics."""
        rng = np.random.default_rng(seed + self.seed)
        return [
            self.batch(self.eval_indices, batch_size, seq_len, rng)
            for _ in range(batches)
        ]

    def close(self) -> None:
        self._file.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    @property
    def index_metadata(self) -> dict:
        return dict(self._meta)


__all__ = ["TinyBrainData", "resolve_tinybrain_path", "TINYBRAIN_ID"]
