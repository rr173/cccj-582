#
# Copyright (c) 2024 NVIDIA CORPORATION. All rights reserved.
# This file is part of the WebDataset library.
# See the LICENSE file for licensing terms (BSD-style).
#

"""Assembly of the good-sample tar and the reverse-location index.

Only fully verified samples are packaged.  Every output member keeps a
mapping back to its unique source member, so output offsets and source
byte ranges can be cross-checked even when two shards use identical
offsets.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import BinaryIO, Callable, Dict, List, Optional, Tuple

from . import ustar
from .manifest import split_wds_name
from .verifier import MemberRecord, SAMPLE_ACCEPTED, ShardResult

_KEY_SAFE = re.compile(r"[^A-Za-z0-9._-]")
COPY_CHUNK = 1 << 20


def sanitize_component(text: str) -> str:
    """Make a shard or key component safe for a flat output member name."""
    cleaned = _KEY_SAFE.sub("_", text)
    return cleaned.strip("._/-") or "x"


def make_new_key(shard: str, key: str, shard_index: int, used: set) -> str:
    """Allocate a globally unique output key for a source (shard, key).

    The key contains no dot, so WebDataset's ``base_plus_ext`` split keeps
    the original member suffix intact.  A numeric suffix resolves any
    remaining collision deterministically.
    """
    base = f"{shard_index:06d}-{sanitize_component(shard)}-{sanitize_component(key)}"
    candidate = base
    counter = 1
    while candidate in used:
        candidate = f"{base}-{counter}"
        counter += 1
    used.add(candidate)
    return candidate


def output_member_name(new_key: str, source_member: str) -> str:
    """Derive the output member name while preserving the WDS suffix."""
    split = split_wds_name(source_member)
    if split is None:
        raise ValueError(f"source member name has no suffix: {source_member!r}")
    _, suffix = split
    if not suffix or "/" in suffix:
        raise ValueError(f"unsupported member name layout: {source_member!r}")
    return f"{new_key}.{suffix}"


@dataclass
class OutputMapping:
    """One output tar member's full provenance chain."""

    output_header_offset: int
    output_content_range: Tuple[int, int]
    output_member: str
    new_key: str
    shard: str
    source_key: str
    source_member: str
    source_header_offset: int
    source_content_range: Tuple[int, int]
    size: int
    digest: Optional[str]

    def to_json(self) -> dict:
        """Serialize to a JSON-compatible dictionary."""
        return {
            "kind": "mapping",
            "output_header_offset": self.output_header_offset,
            "output_content_range": list(self.output_content_range),
            "output_member": self.output_member,
            "new_key": self.new_key,
            "shard": self.shard,
            "source_key": self.source_key,
            "source_member": self.source_member,
            "source_header_offset": self.source_header_offset,
            "source_content_range": list(self.source_content_range),
            "size": self.size,
            "digest": self.digest,
        }


@dataclass
class PackageResult:
    """Summary of one packaging pass."""

    output_path: str
    mappings: List[OutputMapping] = field(default_factory=list)
    accepted_samples: int = 0
    rejected_samples: int = 0
    output_size: int = 0

    def index_by_source(self) -> Dict[Tuple[str, int], OutputMapping]:
        """Map (shard, source header offset) to the unique output member."""
        return {(m.shard, m.source_header_offset): m for m in self.mappings}

    def index_by_output(self) -> Dict[int, OutputMapping]:
        """Map output header offset to the unique output member."""
        return {m.output_header_offset: m for m in self.mappings}


def package_samples(
    output: BinaryIO,
    output_path: str,
    shard_results: List[ShardResult],
    *,
    spool_openers: Callable[[str], BinaryIO],
) -> PackageResult:
    """Write accepted samples into one WebDataset-readable tar.

    Args:
        output: Opened binary file receiving the good tar.
        output_path: Path of ``output``, recorded in the result.
        shard_results: Verification results in processing order.
        spool_openers: Callable mapping a spool path to a fresh binary
            file handle; spools are read in bounded chunks.

    Returns:
        Mappings and counters for the whole packaging pass.
    """
    result = PackageResult(output_path=output_path)
    used_keys: set = set()
    position = 0

    def write(data: bytes) -> int:
        nonlocal position
        output.write(data)
        position += len(data)
        return position

    for shard_index, shard_result in enumerate(shard_results):
        records_by_key: Dict[str, List[MemberRecord]] = {}
        for record in shard_result.member_records:
            records_by_key.setdefault(record.entry.key, []).append(record)

        spool_handles: Dict[str, BinaryIO] = {}
        try:
            for sample in shard_result.sample_records:
                if sample.verdict != SAMPLE_ACCEPTED:
                    result.rejected_samples += 1
                    continue
                new_key = make_new_key(
                    shard_result.shard, sample.key, shard_index, used_keys
                )
                sample.new_key = new_key
                records = records_by_key[sample.key]
                for record in records:
                    mapping = _write_member(
                        write=write,
                        spool_handles=spool_handles,
                        spool_openers=spool_openers,
                        shard_result=shard_result,
                        record=record,
                        new_key=new_key,
                    )
                    sample.output_offsets[record.entry.member] = mapping.output_header_offset
                    result.mappings.append(mapping)
                result.accepted_samples += 1
        finally:
            for handle in spool_handles.values():
                handle.close()

    write(b"\x00" * (ustar.HEADER_SIZE * 2))
    result.output_size = position
    return result


def _write_member(
    *,
    write: Callable[[bytes], int],
    spool_handles: Dict[str, BinaryIO],
    spool_openers: Callable[[str], BinaryIO],
    shard_result: ShardResult,
    record: MemberRecord,
    new_key: str,
) -> OutputMapping:
    """Write one verified member from spool to the output tar."""
    entry = record.entry
    if record.spool_start is None or not shard_result.spool_path:
        raise RuntimeError(f"verified member {entry.member} has no spooled content")
    if shard_result.spool_path not in spool_handles:
        spool_handles[shard_result.spool_path] = spool_openers(shard_result.spool_path)
    spool = spool_handles[shard_result.spool_path]

    member_name = output_member_name(new_key, entry.member)
    header = ustar.build_header(member_name, entry.size)
    header_offset = write(header) - len(header)
    content_start = header_offset + ustar.HEADER_SIZE

    spool.seek(record.spool_start)
    remaining = entry.size
    while remaining > 0:
        chunk = spool.read(min(COPY_CHUNK, remaining))
        if not chunk:
            raise RuntimeError(
                f"spool truncated for {entry.shard}/{entry.member} at {record.spool_start}"
            )
        write(chunk)
        remaining -= len(chunk)
    padding = ustar.pad_for(entry.size)
    if padding:
        write(b"\x00" * padding)
    content_end = content_start + entry.size

    return OutputMapping(
        output_header_offset=header_offset,
        output_content_range=(content_start, content_end),
        output_member=member_name,
        new_key=new_key,
        shard=entry.shard,
        source_key=entry.key,
        source_member=entry.member,
        source_header_offset=entry.offset,
        source_content_range=entry.byte_range,
        size=entry.size,
        digest=record.actual_digest,
    )


def write_jsonl(path: str, rows) -> str:
    """Write rows as JSON Lines and return the path."""
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True))
            handle.write("\n")
    return path
