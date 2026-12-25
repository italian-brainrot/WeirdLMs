"""Offline data utilities for the cached TinyBrain JSONL dataset.

The dataset is stored as JSONL, with one document per line.  This module keeps
an on-disk byte-offset index so records can be visited in a shuffled order
without loading the 8 GB file into memory.  Documents are UTF-8 encoded and
packed into fixed-length sequences; byte 256 is reserved for EOS.
"""

from __future__ import annotations

import json
import os
from array import array
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Self

import numpy as np


class ByteTokenizer:
    """A dependency-free UTF-8 byte tokenizer with one EOS token.

    Token IDs 0..255 represent bytes and ID 256 represents EOS.  Keeping the
    vocabulary small makes the model usable immediately, even offline.
    """

    vocab_size = 257
    eos_token_id = 256

    def encode(self, text: str, add_eos: bool = True) -> np.ndarray:
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        raw = text.encode("utf-8")
        tokens = np.empty(len(raw) + int(add_eos), dtype=np.uint16)
        if raw:
            tokens[: len(raw)] = np.frombuffer(raw, dtype=np.uint8)
        if add_eos:
            tokens[-1] = self.eos_token_id
        return tokens

    def decode(self, tokens: Iterable[int]) -> str:
        """Decode bytes up to the first EOS; invalid UTF-8 is replaced."""
        raw = bytearray()
        for token in tokens:
            token = int(token)
            if token == self.eos_token_id:
                break
            if not 0 <= token < 256:
                raise ValueError(f"invalid byte token: {token}")
            raw.append(token)
        return bytes(raw).decode("utf-8", errors="replace")


class JsonlIndex:
    """Random-access index for a JSONL file.

    The index is a memory-mapped uint64 NumPy array of byte offsets.  Cache
    files are keyed by the source path, size, and nanosecond mtime, so a stale
    index is not silently reused after the dataset changes.
    """

    def __init__(self, path: str | os.PathLike[str], offsets: np.ndarray,
                 metadata: dict | None = None):
        self.path = Path(path).resolve()
        self.offsets = offsets
        self.metadata = metadata or {}
        self._handle = None

    @property
    def records(self) -> int:
        return int(self.offsets.shape[0])

    @classmethod
    def build(cls, path: str | os.PathLike[str], cache_dir: str | os.PathLike[str] = ".arc_cache",
              rebuild: bool = False) -> JsonlIndex:
        path = Path(path).resolve()
        stat = path.stat()
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        # The path hash prevents collisions between identically named files.
        import hashlib
        path_hash = hashlib.sha256(str(path).encode("utf-8")).hexdigest()[:12]
        stem = f"{path.stem}-{path_hash}-{stat.st_size}-{stat.st_mtime_ns}"
        cache_path = cache_dir / f"{stem}.offsets.npy"
        metadata_path = cache_dir / f"{stem}.json"
        expected = {
            "format": "arc-lm-jsonl-offsets-v1",
            "source_path": str(path),
            "size_bytes": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
        }

        if cache_path.exists() and metadata_path.exists() and not rebuild:
            try:
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                if all(metadata.get(k) == v for k, v in expected.items()):
                    offsets = np.load(cache_path, mmap_mode="r")
                    metadata["records"] = int(offsets.shape[0])
                    return cls(path, offsets, metadata)
            except (OSError, ValueError, json.JSONDecodeError):
                # Rebuild a partially written or incompatible cache.
                pass

        offsets_array = array("Q")
        with path.open("rb") as handle:
            while True:
                offset = handle.tell()
                line = handle.readline()
                if not line:
                    break
                if line.strip():
                    offsets_array.append(offset)
        offsets = np.asarray(offsets_array, dtype=np.uint64)
        if offsets.size == 0:
            raise ValueError(f"no JSONL records found in {path}")
        metadata = {**expected, "records": int(offsets.size)}
        # Write both files atomically enough for a single-user training job.
        np.save(cache_path, offsets)
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        return cls(path, offsets, metadata)

    def read_record(self, index: int) -> dict:
        if not 0 <= index < self.records:
            raise IndexError(f"record index {index} outside [0, {self.records})")
        if self._handle is None:
            self._handle = self.path.open("rb")
        self._handle.seek(int(self.offsets[index]))
        line = self._handle.readline()
        record = json.loads(line)
        if not isinstance(record, dict):
            raise TypeError(f"record {index} is not a JSON object")
        return record

    def read_text(self, index: int) -> str:
        record = self.read_record(index)
        text = record.get("text")
        if not isinstance(text, str):
            raise TypeError(f"record {index} 'text' field must be a string")
        return text

    def close(self) -> None:
        if self._handle is not None:
            self._handle.close()
            self._handle = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_args) -> None:
        self.close()


class PackedBatchStream:
    """Shuffle documents and yield packed, fixed-size uint16 batches.

    A stream owns a small token buffer.  Its state can be saved at a checkpoint
    and restored exactly: the epoch determines the deterministic permutation,
    while ``position`` and ``buffer`` locate the next unread record/token.
    Incomplete tokens at an epoch boundary are discarded; with the full
    TinyBrain dataset this is a negligible fraction of an epoch.
    """

    def __init__(self, index: JsonlIndex, tokenizer: ByteTokenizer,
                 batch_size: int, seq_len: int, seed: int = 0,
                 shuffle: bool = True, max_records: int | None = None,
                 indices: np.ndarray | None = None):
        if batch_size <= 0 or seq_len < 2:
            raise ValueError("batch_size must be positive and seq_len must be >= 2")
        if max_records is not None and max_records <= 0:
            raise ValueError("max_records must be positive or None")
        self.index = index
        self.tokenizer = tokenizer
        self.batch_size = int(batch_size)
        self.seq_len = int(seq_len)
        self.seed = int(seed)
        self.shuffle = bool(shuffle)
        self.max_records = max_records
        self.indices = (np.arange(index.records, dtype=np.int64) if indices is None
                        else np.asarray(indices, dtype=np.int64).copy())
        if self.indices.size == 0:
            raise ValueError("the record subset is empty")
        self.epoch = 0
        self.position = 0
        self.buffer = np.empty(0, dtype=np.uint16)
        self.records_read = 0
        self.sequences_yielded = 0
        self.order = self._make_order(self.epoch)

    @property
    def batch_tokens(self) -> int:
        return self.batch_size * self.seq_len

    def _make_order(self, epoch: int) -> np.ndarray:
        if self.shuffle:
            rng = np.random.default_rng(np.random.SeedSequence([self.seed, epoch]))
            order = rng.permutation(self.indices)
        else:
            order = self.indices.copy()
        if self.max_records is not None:
            order = order[: self.max_records]
        if order.size == 0:
            raise ValueError("max_records produced an empty epoch")
        return order.astype(np.int64, copy=False)

    def _start_next_epoch(self) -> None:
        # Do not carry a partial batch across a document-order epoch boundary.
        self.buffer = np.empty(0, dtype=np.uint16)
        self.epoch += 1
        self.position = 0
        self.order = self._make_order(self.epoch)

    def next_batch(self) -> np.ndarray:
        target = self.batch_tokens
        # The guard is only for tiny custom datasets that cannot fill even one
        # batch in an epoch.  Normal TinyBrain epochs contain millions of tokens.
        epoch_transitions = 0
        while self.buffer.size < target:
            if self.position >= self.order.size:
                if epoch_transitions >= 1:
                    raise RuntimeError(
                        "record subset cannot fill a batch; provide more records "
                        "or reduce batch_size/seq_len"
                    )
                epoch_transitions += 1
                self._start_next_epoch()
            record_index = int(self.order[self.position])
            self.position += 1
            text = self.index.read_text(record_index)
            tokens = self.tokenizer.encode(text)
            self.buffer = np.concatenate((self.buffer, tokens))
            self.records_read += 1

        batch = self.buffer[:target].reshape(self.batch_size, self.seq_len).copy()
        self.buffer = self.buffer[target:].copy()
        self.sequences_yielded += self.batch_size
        return batch

    def state_dict(self) -> dict:
        return {
            "epoch": int(self.epoch),
            "position": int(self.position),
            "buffer": self.buffer.tobytes(),
            "records_read": int(self.records_read),
            "sequences_yielded": int(self.sequences_yielded),
        }

    def load_state_dict(self, state: dict) -> None:
        self.epoch = int(state["epoch"])
        self.position = int(state["position"])
        buffer = state["buffer"]
        if isinstance(buffer, str):
            buffer = buffer.encode("latin1")
        self.buffer = np.frombuffer(buffer, dtype=np.uint16).copy()
        self.records_read = int(state["records_read"])
        self.sequences_yielded = int(state["sequences_yielded"])
        self.order = self._make_order(self.epoch)
        if not 0 <= self.position <= self.order.size:
            raise ValueError("invalid stream position in checkpoint")

    def __iter__(self) -> Iterator[np.ndarray]:
        while True:
            yield self.next_batch()
