#
# Copyright (c) 2024 NVIDIA CORPORATION. All rights reserved.
# This file is part of the WebDataset library.
# See the LICENSE file for licensing terms (BSD-style).
#

"""Single-pass tar verification against a handover manifest.

The verifier jumps between manifest offsets by *skipping bytes*, never by
seeking.  Each manifest entry is checked at its own trusted offset, so a
corrupt header cannot derail verification of members that follow it.
Verified bytes are streamed to a temporary spool file; only complete,
fully verified samples are copied into the good-sample tar.
"""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass, field
from typing import BinaryIO, Dict, List, Optional

from . import ustar
from .manifest import ManifestEntry, ParsedManifest
from .streaming import StreamReader, stream_content

# Member-level verification status.
STATUS_VERIFIED = "VERIFIED"
STATUS_BAD_HEADER = "BAD_HEADER"
STATUS_NAME_MISMATCH = "NAME_MISMATCH"
STATUS_SIZE_MISMATCH = "SIZE_MISMATCH"
STATUS_DIGEST_MISMATCH = "DIGEST_MISMATCH"
STATUS_TRUNCATED = "TRUNCATED"
STATUS_MISSING = "MISSING"

# Sample-level verdicts.
SAMPLE_ACCEPTED = "ACCEPTED"
SAMPLE_REJECTED = "REJECTED"


@dataclass
class MemberRecord:
    """Verification result for one manifest member.

    Attributes:
        entry: The manifest row this record answers.
        status: One of the STATUS_* constants.
        detail: Human-readable explanation when status is not VERIFIED.
        actual_name: Name found in the tar header, if a header was read.
        actual_size: Content bytes actually observed.
        actual_digest: Digest computed over the observed content, if any.
        spool_start: Content offset inside the shard spool file, if spooled.
        header_ok: Whether a valid ustar regular-file header was present.
    """

    entry: ManifestEntry
    status: str
    detail: str = ""
    actual_name: Optional[str] = None
    actual_size: Optional[int] = None
    actual_digest: Optional[str] = None
    spool_start: Optional[int] = None
    header_ok: bool = False

    def to_json(self) -> dict:
        """Serialize to a JSON-compatible dictionary."""
        entry = self.entry
        content_start, content_end = entry.byte_range
        return {
            "kind": "member",
            "shard": entry.shard,
            "key": entry.key,
            "member": entry.member,
            "manifest_line": entry.line_no,
            "header_offset": entry.offset,
            "expected_size": entry.size,
            "actual_size": self.actual_size,
            "content_range": [content_start, content_end],
            "digest_algorithm": entry.digest_algorithm,
            "expected_digest": entry.digest_value,
            "actual_digest": self.actual_digest,
            "status": self.status,
            "header_ok": self.header_ok,
            "detail": self.detail,
        }


@dataclass
class SampleRecord:
    """Acceptance verdict for one sample listed in the manifest.

    Attributes:
        shard: Source shard id.
        key: Source sample key.
        verdict: ACCEPTED or REJECTED.
        members: Member names belonging to the sample.
        failed_members: Member names that did not verify.
        new_key: Key under which an accepted sample was delivered.
        output_offsets: Output header offset per member, when accepted.
    """

    shard: str
    key: str
    verdict: str
    members: List[str]
    failed_members: List[str] = field(default_factory=list)
    new_key: Optional[str] = None
    output_offsets: Dict[str, int] = field(default_factory=dict)

    def to_json(self) -> dict:
        """Serialize to a JSON-compatible dictionary."""
        return {
            "kind": "sample",
            "shard": self.shard,
            "key": self.key,
            "verdict": self.verdict,
            "new_key": self.new_key,
            "members": self.members,
            "failed_members": self.failed_members,
            "output_offsets": self.output_offsets,
        }


@dataclass
class ShardResult:
    """Everything learned while verifying one shard."""

    shard: str
    member_records: List[MemberRecord] = field(default_factory=list)
    sample_records: List[SampleRecord] = field(default_factory=list)
    spool_path: Optional[str] = None
    stream_length: Optional[int] = None
    unregistered_bytes: int = 0


class ShardVerifier:
    """Verify one tar byte stream against its parsed manifest.

    The stream is consumed exactly once, sequentially.  Content is
    spooled to a temporary regular file so memory stays bounded
    independently of member and archive sizes.
    """

    def __init__(
        self,
        shard: str,
        manifest: ParsedManifest,
        stream: BinaryIO,
        spool_dir: str,
        *,
        chunk_size: int = 1 << 20,
    ):
        """Create a verifier.

        Args:
            shard: Source shard id.
            manifest: Parsed handover manifest for this shard.
            stream: One-shot, non-seekable tar byte stream.
            spool_dir: Directory for the temporary content spool.
            chunk_size: Reusable read buffer size in bytes.
        """
        self.shard = shard
        self.manifest = manifest
        self.reader = StreamReader(stream, chunk_size=chunk_size)
        self._spool_fd, self.spool_path = tempfile.mkstemp(
            prefix=f"accept-{shard}-", suffix=".spool", dir=spool_dir
        )
        self.spool: BinaryIO = os.fdopen(self._spool_fd, "w+b")
        self.result = ShardResult(shard=shard, spool_path=self.spool_path)
        self._records_by_offset: Dict[int, MemberRecord] = {}

    def close(self) -> None:
        """Close and remove the spool file."""
        try:
            self.spool.close()
        finally:
            if self.spool_path and os.path.exists(self.spool_path):
                os.unlink(self.spool_path)
            self.spool_path = None

    def run(self) -> ShardResult:
        """Execute verification and return the per-shard result."""
        try:
            for entry in self.manifest.entries:
                self._process_entry(entry)
            self.result.stream_length = self.reader.position
            self._finalize_samples()
        finally:
            self.spool.flush()
        return self.result

    def _process_entry(self, entry: ManifestEntry) -> None:
        """Verify one manifest entry at its recorded offset."""
        pos = self.reader.position
        if entry.offset < pos:
            # An earlier truncated or oversized member consumed this
            # offset; the entry cannot be reached independently anymore.
            record = MemberRecord(
                entry=entry,
                status=STATUS_MISSING,
                detail=f"offset {entry.offset} already consumed (stream at {pos})",
            )
            self._store(record)
            return

        if entry.offset > pos:
            gap = entry.offset - pos
            moved = self.reader.skip(gap)
            self.result.unregistered_bytes += moved
            if moved < gap:
                record = MemberRecord(
                    entry=entry,
                    status=STATUS_TRUNCATED,
                    detail=(
                        f"stream ended {gap - moved} bytes before header offset {entry.offset}"
                    ),
                )
                self._store(record)
                return

        header_bytes = self.reader.read_exact(ustar.HEADER_SIZE)
        if header_bytes is None or len(header_bytes) < ustar.HEADER_SIZE:
            record = MemberRecord(
                entry=entry,
                status=STATUS_TRUNCATED,
                detail=f"header at offset {entry.offset} is truncated",
                actual_size=0,
            )
            self._store(record)
            return

        try:
            header = ustar.parse_header(header_bytes)
        except ustar.UstarError as exc:
            # A bad header is fatal for this member only.  The declared
            # content area is skipped if possible, letting later trusted
            # offsets recover independently.
            record = MemberRecord(
                entry=entry,
                status=STATUS_BAD_HEADER,
                detail=str(exc),
                actual_name=None,
            )
            self._recover_after_bad_header(entry)
            self._store(record)
            return

        record = MemberRecord(
            entry=entry,
            status=STATUS_VERIFIED,
            actual_name=header.name,
            header_ok=True,
        )
        name_bad = header.name != entry.member
        size_bad = header.size != entry.size
        if name_bad:
            record.status = STATUS_NAME_MISMATCH
            record.detail = f"header name {header.name!r} != manifest {entry.member!r}"
        if size_bad:
            record.status = STATUS_SIZE_MISMATCH
            record.detail = f"header size {header.size} != manifest size {entry.size}"

        # Stream the header-declared content regardless of size mismatch:
        # hash it and keep the observed length for the record.  Only
        # members that can still be accepted are spooled, so rejected
        # samples never occupy spool disk space.
        eligible = not name_bad and not size_bad
        content = stream_content(
            self.reader,
            header.size,
            algorithm=entry.digest_algorithm,
            sink=self.spool if eligible else None,
        )
        record.actual_size = content.size
        record.actual_digest = content.digest
        record.spool_start = content.spool_start
        if content.truncated:
            record.status = STATUS_TRUNCATED
            record.detail = "stream ended inside member content or padding"
        elif entry.digest_value is not None and content.digest != entry.digest_value:
            digest_detail = (
                f"digest {content.digest} != expected {entry.digest_value}"
            )
            # Size/name mismatches take precedence; still surface the
            # digest observation in the detail for reviewers.
            if record.status == STATUS_VERIFIED:
                record.status = STATUS_DIGEST_MISMATCH
                record.detail = digest_detail
            else:
                record.detail = f"{record.detail}; {digest_detail}"
        self._store(record)

    def _recover_after_bad_header(self, entry: ManifestEntry) -> None:
        """Skip the manifest-declared content area after a bad header.

        The header's own size field is untrustworthy, so the manifest's
        expected size is used to reach the next trusted offset.  A short
        stream simply ends; remaining entries are marked later.
        """
        # Header bytes already consumed; skip the content region now.
        self.reader.skip(ustar.round_to_block(entry.size))

    def _store(self, record: MemberRecord) -> None:
        self.result.member_records.append(record)
        self._records_by_offset[record.entry.offset] = record

    def _finalize_samples(self) -> None:
        """Turn member records into per-sample verdicts."""
        for key, entries in self.manifest.by_key.items():
            records = [self._records_by_offset[e.offset] for e in entries]
            failed = [r.entry.member for r in records if r.status != STATUS_VERIFIED]
            verdict = SAMPLE_REJECTED if failed else SAMPLE_ACCEPTED
            sample = SampleRecord(
                shard=self.shard,
                key=key,
                verdict=verdict,
                members=[e.member for e in entries],
                failed_members=failed,
            )
            self.result.sample_records.append(sample)
