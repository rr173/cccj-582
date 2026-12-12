#
# Copyright (c) 2024 NVIDIA CORPORATION. All rights reserved.
# This file is part of the WebDataset library.
# See the LICENSE file for licensing terms (BSD-style).
#

"""Handover manifest loading and validation.

A manifest is JSON Lines.  One line describes one member::

    {"shard": "shard-000", "key": "sample7", "member": "sample7.png",
     "offset": 1024, "size": 12345,
     "digest": {"algorithm": "sha256", "value": "ab..."}}

Manifest rows are validated structurally before the tar stream is
opened, so a malformed handover list never consumes the one-shot input.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import BinaryIO, Dict, List, Optional, Tuple

DIGEST_ALGORITHMS = {
    "md5",
    "sha1",
    "sha224",
    "sha256",
    "sha384",
    "sha512",
    "blake2b",
    "blake2s",
}

# Same split rule as WebDataset's base_plus_ext: a dot-free base followed
# by a suffix that contains no path separator.
_WDS_NAME = re.compile(r"^((?:.*/|)[^.]+)[.]([^/]*)$")


class ManifestError(ValueError):
    """Raised when a handover manifest is structurally invalid."""


def split_wds_name(name: str) -> Optional[Tuple[str, str]]:
    """Split a member name into (base, suffix) under WDS rules.

    Args:
        name: Member name recorded in the manifest.

    Returns:
        The (base, suffix) pair, or None when the name has no WDS suffix.
    """
    match = _WDS_NAME.match(name)
    if not match:
        return None
    return match.group(1), match.group(2)


@dataclass
class ManifestEntry:
    """One member record from the handover manifest.

    Attributes:
        shard: Source shard identifier.
        key: Source sample key within the shard.
        member: Member name as it must appear in the tar header.
        offset: Header start offset within the source tar byte stream.
        size: Expected content size in bytes.
        digest_algorithm: Expected digest algorithm, or None.
        digest_value: Expected lowercase hex digest, or None.
        line_no: Source line number (1-based) for diagnostics.
    """

    shard: str
    key: str
    member: str
    offset: int
    size: int
    digest_algorithm: Optional[str]
    digest_value: Optional[str]
    line_no: int

    @property
    def byte_range(self) -> Tuple[int, int]:
        """Half-open source byte interval of the content [start, end)."""
        return self.offset + 512, self.offset + 512 + self.size

    @property
    def suffix(self) -> str:
        """WebDataset-style suffix (everything after the first dot)."""
        _, dot, suffix = self.member.partition(".")
        return suffix if dot else ""


@dataclass
class ParsedManifest:
    """Manifest rows grouped for processing.

    Attributes:
        entries: Entries sorted by source offset.
        by_key: Entries belonging to each sample key, in manifest order.
    """

    entries: List[ManifestEntry] = field(default_factory=list)
    by_key: Dict[str, List[ManifestEntry]] = field(default_factory=dict)


def _require_str(row: dict, name: str, line_no: int) -> str:
    value = row.get(name)
    if not isinstance(value, str) or not value:
        raise ManifestError(f"line {line_no}: field {name!r} must be a non-empty string")
    return value


def _require_int(row: dict, name: str, line_no: int) -> int:
    value = row.get(name)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ManifestError(f"line {line_no}: field {name!r} must be an integer")
    return value


def parse_manifest(stream: BinaryIO, expected_shard: str) -> ParsedManifest:
    """Parse and validate one shard's JSON Lines manifest.

    Args:
        stream: Text or binary stream of JSON Lines.
        expected_shard: Shard id every row must carry.

    Returns:
        Entries sorted by offset, plus per-key groupings.

    Raises:
        ManifestError: On any structural or consistency violation.
    """
    parsed = ParsedManifest()
    seen_pairs: set = set()
    line_no = 0
    text_stream = _iter_text_lines(stream)
    for raw_line in text_stream:
        line_no += 1
        line = raw_line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ManifestError(f"line {line_no}: invalid JSON: {exc.msg}") from exc
        if not isinstance(row, dict):
            raise ManifestError(f"line {line_no}: manifest row must be an object")

        shard = _require_str(row, "shard", line_no)
        if shard != expected_shard:
            raise ManifestError(
                f"line {line_no}: shard {shard!r} does not match expected {expected_shard!r}"
            )
        key = _require_str(row, "key", line_no)
        member = _require_str(row, "member", line_no)
        if split_wds_name(member) is None:
            raise ManifestError(
                f"line {line_no}: member {member!r} needs a WebDataset name suffix"
            )
        offset = _require_int(row, "offset", line_no)
        size = _require_int(row, "size", line_no)
        if offset < 0:
            raise ManifestError(f"line {line_no}: offset must be >= 0")
        if size < 0:
            raise ManifestError(f"line {line_no}: size must be >= 0")

        digest = row.get("digest")
        algorithm = value = None
        if digest is not None:
            if not isinstance(digest, dict):
                raise ManifestError(f"line {line_no}: digest must be an object")
            algorithm = digest.get("algorithm")
            value = digest.get("value")
            if not isinstance(algorithm, str) or algorithm.lower() not in DIGEST_ALGORITHMS:
                raise ManifestError(
                    f"line {line_no}: unsupported digest algorithm {algorithm!r}"
                )
            algorithm = algorithm.lower()
            if not isinstance(value, str) or not value:
                raise ManifestError(f"line {line_no}: digest.value must be a non-empty string")
            value = value.lower()
            try:
                bytes.fromhex(value)
            except ValueError as exc:
                raise ManifestError(f"line {line_no}: digest.value is not hexadecimal") from exc

        pair = (key, member)
        if pair in seen_pairs:
            raise ManifestError(f"line {line_no}: duplicate (key, member) pair {pair}")
        seen_pairs.add(pair)

        entry = ManifestEntry(
            shard=shard,
            key=key,
            member=member,
            offset=offset,
            size=size,
            digest_algorithm=algorithm,
            digest_value=value,
            line_no=line_no,
        )
        parsed.entries.append(entry)
        parsed.by_key.setdefault(key, []).append(entry)

    if not parsed.entries:
        raise ManifestError(f"manifest for shard {expected_shard!r} contains no entries")

    parsed.entries.sort(key=lambda item: (item.offset, item.line_no))
    prev = None
    for entry in parsed.entries:
        if prev is not None and entry.offset < prev.offset + 512 + prev.size:
            raise ManifestError(
                f"manifest entries overlap at offsets {prev.offset} and {entry.offset}"
            )
        prev = entry
    for key, group in parsed.by_key.items():
        suffixes = [entry.suffix for entry in group]
        if len(set(suffixes)) != len(suffixes):
            raise ManifestError(f"duplicate member suffixes for sample key {key!r}")
    return parsed


def _iter_text_lines(stream: BinaryIO):
    """Yield decoded lines from a binary or text stream."""
    for raw in stream:
        if isinstance(raw, bytes):
            yield raw.decode("utf-8")
        else:
            yield raw
