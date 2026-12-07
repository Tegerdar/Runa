"""Binary token shard format, writer, manifest, and zero-copy distributed reader."""

from __future__ import annotations

import json
import struct
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

SHARD_MAGIC = b"RUNA0001"
SHARD_VERSION = 1
HEADER_SIZE = 256
HEADER_STRUCT = struct.Struct("<8sIIIQQQQ")

DTYPE_TO_CODE: dict[str, tuple[int, np.dtype[Any]]] = {
    "uint16": (1, np.dtype("<u2")),
    "uint32": (2, np.dtype("<u4")),
}
CODE_TO_DTYPE: dict[int, tuple[str, np.dtype[Any]]] = {
    1: ("uint16", np.dtype("<u2")),
    2: ("uint32", np.dtype("<u4")),
}


@dataclass(frozen=True)
class ShardHeader:
    """Metadata header stored in the first 256 bytes of every `.bin` token shard."""

    magic: bytes
    version: int
    dtype_name: str
    vocab_size: int
    num_tokens: int
    num_bytes: int
    num_docs: int
    eos_id: int


def write_shard(
    path: str | Path,
    tokens: np.ndarray,
    vocab_size: int,
    num_bytes: int,
    num_docs: int,
    eos_id: int,
    dtype: str = "uint16",
) -> Path:
    """Write a binary token shard with a 256-byte header followed by packed token IDs."""
    if dtype not in DTYPE_TO_CODE:
        raise ValueError(f"Unsupported shard dtype {dtype!r}; expected 'uint16' or 'uint32'.")
    dtype_code, np_dtype = DTYPE_TO_CODE[dtype]

    arr = np.asarray(tokens)
    if arr.ndim != 1:
        raise ValueError(f"Shard tokens must be 1D, got shape {arr.shape}.")

    if dtype == "uint16":
        if vocab_size > 65_536:
            raise ValueError(
                f"vocab_size={vocab_size} exceeds uint16 capacity (65536); use dtype='uint32'."
            )
        if arr.size > 0 and int(arr.max()) >= 65_536:
            raise ValueError(f"Token ID {int(arr.max())} overflows uint16.")

    packed_tokens = arr.astype(np_dtype, copy=False)
    header_bytes = HEADER_STRUCT.pack(
        SHARD_MAGIC,
        SHARD_VERSION,
        dtype_code,
        int(vocab_size),
        int(packed_tokens.size),
        int(num_bytes),
        int(num_docs),
        int(eos_id),
    )
    padded_header = header_bytes + b"\x00" * (HEADER_SIZE - len(header_bytes))

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as handle:
        handle.write(padded_header)
        handle.write(packed_tokens.tobytes(order="C"))
    return out_path


def read_shard_header(path: str | Path) -> ShardHeader:
    """Read and validate the 256-byte header from a `.bin` token shard."""
    shard_path = Path(path)
    with shard_path.open("rb") as handle:
        raw = handle.read(HEADER_SIZE)
    if len(raw) < HEADER_SIZE:
        raise ValueError(f"Shard {shard_path} is smaller than {HEADER_SIZE}-byte header.")

    magic, version, dtype_code, vocab_size, num_tokens, num_bytes, num_docs, eos_id = (
        HEADER_STRUCT.unpack(raw[: HEADER_STRUCT.size])
    )
    if magic != SHARD_MAGIC:
        raise ValueError(f"Invalid shard magic {magic!r} in {shard_path}; expected {SHARD_MAGIC!r}.")
    if version != SHARD_VERSION:
        raise ValueError(f"Unsupported shard version {version} in {shard_path}.")
    if dtype_code not in CODE_TO_DTYPE:
        raise ValueError(f"Unknown dtype code {dtype_code} in {shard_path}.")

    dtype_name, _ = CODE_TO_DTYPE[dtype_code]
    return ShardHeader(
        magic=magic,
        version=version,
        dtype_name=dtype_name,
        vocab_size=vocab_size,
        num_tokens=num_tokens,
        num_bytes=num_bytes,
        num_docs=num_docs,
        eos_id=eos_id,
    )


def open_shard_tokens(path: str | Path) -> np.memmap:
    """Memory-map a `.bin` shard's token array zero-copy in read-only mode."""
    shard_path = Path(path)
    header = read_shard_header(shard_path)
    _, np_dtype = DTYPE_TO_CODE[header.dtype_name]
    return np.memmap(
        shard_path,
        dtype=np_dtype,
        mode="r",
        offset=HEADER_SIZE,
        shape=(header.num_tokens,),
    )


class ShardWriter:
    """Buffered writer that packs tokenized documents into fixed-size `.bin` shards."""

    def __init__(
        self,
        output_dir: str | Path,
        prefix: str,
        vocab_size: int,
        eos_id: int,
        tokens_per_shard: int = 50_000_000,
        dtype: str = "uint16",
    ) -> None:
        if dtype not in DTYPE_TO_CODE:
            raise ValueError(f"Unsupported shard dtype {dtype!r}.")
        if dtype == "uint16" and vocab_size > 65_536:
            raise ValueError(
                f"vocab_size={vocab_size} exceeds uint16 capacity (65536); use dtype='uint32'."
            )
        if tokens_per_shard <= 0:
            raise ValueError("tokens_per_shard must be positive.")

        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.prefix = prefix
        self.vocab_size = vocab_size
        self.eos_id = eos_id
        self.tokens_per_shard = tokens_per_shard
        self.dtype = dtype
        _, self._np_dtype = DTYPE_TO_CODE[dtype]

        self._buffer = np.empty(tokens_per_shard, dtype=self._np_dtype)
        self._buf_pos = 0
        self._shard_bytes = 0
        self._shard_docs = 0
        self._shard_idx = 0
        self.written_shards: list[dict[str, Any]] = []

    def _flush(self) -> None:
        if self._buf_pos == 0:
            return
        filename = f"{self.prefix}_{self._shard_idx:05d}.bin"
        shard_path = self.output_dir / filename
        write_shard(
            path=shard_path,
            tokens=self._buffer[: self._buf_pos],
            vocab_size=self.vocab_size,
            num_bytes=self._shard_bytes,
            num_docs=self._shard_docs,
            eos_id=self.eos_id,
            dtype=self.dtype,
        )
        self.written_shards.append(
            {
                "path": filename,
                "num_tokens": self._buf_pos,
                "num_bytes": self._shard_bytes,
                "num_docs": self._shard_docs,
            }
        )
        self._shard_idx += 1
        self._buf_pos = 0
        self._shard_bytes = 0
        self._shard_docs = 0

    def add_document(self, token_ids: Sequence[int], doc_bytes: int) -> None:
        """Append one document's token IDs (plus trailing EOS) across shard boundaries."""
        full_doc = np.asarray([*token_ids, self.eos_id], dtype=self._np_dtype)
        offset = 0
        total = full_doc.size
        doc_counted_in_shard = False

        while offset < total:
            space = self.tokens_per_shard - self._buf_pos
            take = min(space, total - offset)
            self._buffer[self._buf_pos : self._buf_pos + take] = full_doc[offset : offset + take]
            self._buf_pos += take

            # Attribute document byte/doc counts to the shard receiving its first tokens.
            if not doc_counted_in_shard:
                self._shard_bytes += doc_bytes
                self._shard_docs += 1
                doc_counted_in_shard = True

            offset += take
            if self._buf_pos == self.tokens_per_shard:
                self._flush()

    def close(self) -> list[dict[str, Any]]:
        """Flush any remaining buffered tokens and return metadata for all written shards."""
        self._flush()
        return list(self.written_shards)


def write_manifest(output_dir: str | Path, manifest: dict[str, Any]) -> Path:
    """Write shard metadata manifest JSON to `output_dir/manifest.json`."""
    out_path = Path(output_dir) / "manifest.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out_path


def load_manifest(path: str | Path) -> dict[str, Any]:
    """Load a shard `manifest.json` file."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


class TokenShardReader:
    """Zero-copy memmap reader yielding deterministic `(x, y)` sequences per rank."""

    def __init__(
        self,
        shard_paths: Sequence[str | Path],
        seq_len: int,
        rank: int = 0,
        world_size: int = 1,
    ) -> None:
        if seq_len <= 0:
            raise ValueError("seq_len must be positive.")
        if world_size <= 0 or not (0 <= rank < world_size):
            raise ValueError(f"Invalid rank={rank} for world_size={world_size}.")

        self.shard_paths = [Path(p) for p in shard_paths]
        self.seq_len = seq_len
        self.rank = rank
        self.world_size = world_size

    def __iter__(self) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        window = self.seq_len + 1
        chunk_idx = 0

        for path in self.shard_paths:
            tokens = open_shard_tokens(path)
            n_windows = max(0, (tokens.size - 1) // self.seq_len)
            for w in range(n_windows):
                start = w * self.seq_len
                if start + window > tokens.size:
                    break
                if chunk_idx % self.world_size == self.rank:
                    view = tokens[start : start + window].astype(np.int64, copy=False)
                    yield view[:-1].copy(), view[1:].copy()
                chunk_idx += 1
