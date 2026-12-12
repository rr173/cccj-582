#
# Copyright (c) 2024 NVIDIA CORPORATION. All rights reserved.
# This file is part of the WebDataset library.
# See the LICENSE file for licensing terms (BSD-style).
#

"""Helpers for building tar bytes and manifests in acceptance tests."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from webdataset.acceptance import ustar


@dataclass
class TarSpec:
    """One member to place inside a synthetic tar."""

    name: str
    data: bytes
    mode: int = 0o644
    mtime: int = 0
    typeflag: bytes = b"0"
    bad_checksum: bool = False
    override_size: Optional[int] = None
    magic: bytes = ustar.USTAR_MAGIC
    version: bytes = ustar.USTAR_VERSION

    @property
    def size(self) -> int:
        return len(self.data)


def raw_header(spec: TarSpec) -> bytearray:
    """Build a header block, optionally with deliberate defects."""
    block = bytearray(
        ustar.build_header(spec.name, spec.size if spec.override_size is None else spec.override_size, mode=spec.mode, mtime=spec.mtime)
    )
    if spec.bad_checksum:
        block[ustar.CHKSUM_FIELD] = b"0000000\x00"
    if spec.typeflag != b"0":
        block[ustar.TYPEFLAG_OFFSET] = ord(spec.typeflag)
    if spec.magic != ustar.USTAR_MAGIC:
        block[ustar.MAGIC_FIELD] = spec.magic.ljust(6, b"\x00")
    if spec.version != ustar.USTAR_VERSION:
        block[ustar.VERSION_FIELD] = spec.version
    return block


def build_tar(specs: List[TarSpec], *, truncate_to: Optional[int] = None) -> Tuple[bytes, Dict[str, int]]:
    """Serialize members, returning bytes and a name->header offset map."""
    parts = []
    offsets = {}
    pos = 0
    for spec in specs:
        offsets[spec.name] = pos
        parts.append(bytes(raw_header(spec)))
        pos += ustar.HEADER_SIZE
        size = spec.override_size if spec.override_size is not None else spec.size
        parts.append(spec.data[:size] if size <= len(spec.data) else spec.data)
        pos += len(parts[-1])
        padding = ustar.pad_for(size)
        if padding:
            parts.append(b"\x00" * padding)
            pos += padding
    parts.append(b"\x00" * (ustar.HEADER_SIZE * 2))
    blob = b"".join(parts)
    if truncate_to is not None:
        blob = blob[:truncate_to]
    return blob, offsets


def digest_hex(data: bytes, algorithm: str = "sha256") -> str:
    return hashlib.new(algorithm, data).hexdigest()


def manifest_rows(
    shard: str,
    specs: List[TarSpec],
    offsets: Dict[str, int],
    *,
    key_of,
    algorithm: str = "sha256",
    size_overrides: Optional[Dict[str, int]] = None,
) -> List[dict]:
    """Build manifest rows matching a synthetic tar layout."""
    size_overrides = size_overrides or {}
    rows = []
    for spec in specs:
        size = size_overrides.get(spec.name, spec.size)
        row = {
            "shard": shard,
            "key": key_of(spec.name),
            "member": spec.name,
            "offset": offsets[spec.name],
            "size": size,
        }
        if algorithm:
            row["digest"] = {
                "algorithm": algorithm,
                "value": digest_hex(spec.data[:size], algorithm)
                if size <= len(spec.data)
                else digest_hex(spec.data, algorithm),
            }
        rows.append(row)
    return rows


def write_jsonl(path: str, rows: List[dict]) -> str:
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row))
            handle.write("\n")
    return path


def key_of_member(name: str) -> str:
    return name.split(".", 1)[0]


class OneShotReader:
    """Binary stream wrapper that forbids seek, like a pipe."""

    def __init__(self, data: bytes):
        self._io = memoryview(data)
        self._pos = 0
        self.seek_calls = 0

    def read(self, size=-1):
        if size is None or size < 0:
            chunk = self._io[self._pos :]
        else:
            chunk = self._io[self._pos : self._pos + size]
        self._pos += len(chunk)
        return bytes(chunk)

    def readinto(self, buf):
        chunk = self.read(len(buf))
        buf[: len(chunk)] = chunk
        return len(chunk)

    def seekable(self):
        return False

    def seek(self, *args):  # pragma: no cover - must never be called
        self.seek_calls += 1
        raise OSError("stream does not support seek")

    def close(self):
        pass


def make_workdir(tmp_path, *parts):
    path = os.path.join(str(tmp_path), *parts)
    os.makedirs(path, exist_ok=True)
    return path
