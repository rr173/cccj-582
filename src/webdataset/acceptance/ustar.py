#
# Copyright (c) 2024 NVIDIA CORPORATION. All rights reserved.
# This file is part of the WebDataset library.
# See the LICENSE file for licensing terms (BSD-style).
#

"""Minimal, allocation-bounded ustar header handling.

Only plain regular files with a single basic POSIX ustar header are
supported.  Long names using the ``prefix`` field are supported, GNU or
PAX extension headers are not.  Nothing in this module reads member
content into memory; callers stream content themselves.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

BLOCK_SIZE = 512
HEADER_SIZE = 512
MAX_NAME_LEN = 100
MAX_PREFIX_LEN = 155
MAX_OCTAL_12 = (1 << 33) - 1  # 11 octal digits in a 12-byte field
MAX_OCTAL_11 = (1 << 24) - 1  # 8 octal digits in an 11-byte field (mode)
NAME_FIELD = slice(0, 100)
MODE_FIELD = slice(100, 108)
UID_FIELD = slice(108, 116)
GID_FIELD = slice(116, 124)
SIZE_FIELD = slice(124, 136)
MTIME_FIELD = slice(136, 148)
CHKSUM_FIELD = slice(148, 156)
TYPEFLAG_OFFSET = 156
LINKNAME_FIELD = slice(157, 257)
MAGIC_FIELD = slice(257, 263)
VERSION_FIELD = slice(263, 265)
PREFIX_FIELD = slice(345, 500)

USTAR_MAGIC = b"ustar\x00"
USTAR_VERSION = b"00"
TYPEFLAG_REGULAR = b"0"
TYPEFLAG_HISTORIC = b"\x00"

_OCTAL_RE = re.compile(rb"^[0-7]*\x00?$")


class UstarError(ValueError):
    """Raised when a tar block is not a valid basic ustar header."""


def _octal_field(block: bytes, field: slice, max_value: int, what: str) -> int:
    """Parse an octal numeric header field.

    The field may be NUL or space terminated.  GNU-style base-256
    encoding and stray digits outside the permitted width are rejected.

    Args:
        block: The 512-byte header block.
        field: Slice locating the field inside the block.
        max_value: Maximum value representable in the field width.
        what: Field name used in error messages.

    Returns:
        The decoded integer.

    Raises:
        UstarError: If the field is not a standard octal number.
    """
    raw = block[field]
    stripped = raw.rstrip(b" \x00")
    if not stripped or not _OCTAL_RE.match(raw.rstrip(b" ")):
        raise UstarError(f"invalid octal field {what}: {raw!r}")
    value = int(stripped, 8)
    if value < 0 or value > max_value:
        raise UstarError(f"octal field {what} out of range: {value}")
    return value


def _text_field(block: bytes, field: slice, what: str) -> str:
    """Decode a NUL-terminated ASCII header field.

    Args:
        block: The 512-byte header block.
        field: Slice locating the field inside the block.
        what: Field name used in error messages.

    Returns:
        The decoded text, with trailing NUL bytes removed.

    Raises:
        UstarError: If the field is not valid ASCII.
    """
    raw = block[field]
    raw = raw.rstrip(b"\x00")
    try:
        return raw.decode("ascii")
    except UnicodeDecodeError as exc:
        raise UstarError(f"non-ASCII field {what}") from exc


@dataclass
class UstarHeader:
    """Fields of a validated basic ustar header.

    Attributes:
        name: Logical member name (prefix joined to the name field).
        size: Declared content size in bytes.
        mode: Declared permission bits.
        uid: Declared owner user id.
        gid: Declared owner group id.
        mtime: Declared modification time (seconds).
        typeflag: The raw single-byte type flag.
        checksum: The checksum value recorded in the header.
    """

    name: str
    size: int
    mode: int
    uid: int
    gid: int
    mtime: int
    typeflag: bytes
    checksum: int

    @property
    def content_blocks(self) -> int:
        """Number of 512-byte blocks occupied by the content."""
        return (self.size + BLOCK_SIZE - 1) // BLOCK_SIZE

    @property
    def content_end(self) -> int:
        """Offset directly after the (padded) content, relative to the header."""
        return HEADER_SIZE + self.content_blocks * BLOCK_SIZE


def checksum_of(block: bytes) -> int:
    """Compute the POSIX ustar checksum of a header block.

    The eight checksum bytes themselves are counted as spaces.

    Args:
        block: A full 512-byte header block.

    Returns:
        The unsigned checksum sum.
    """
    return sum(block[: CHKSUM_FIELD.start]) + 8 * ord(" ") + sum(block[CHKSUM_FIELD.stop :])


def parse_header(block: bytes) -> UstarHeader:
    """Validate and parse a basic ustar header block.

    Args:
        block: Exactly 512 bytes read from the tar stream.

    Returns:
        The parsed header fields.

    Raises:
        UstarError: If the block is not a valid regular-file ustar header.
    """
    if len(block) != HEADER_SIZE:
        raise UstarError(f"header block has {len(block)} bytes, expected {HEADER_SIZE}")
    if block == b"\x00" * HEADER_SIZE:
        raise UstarError("zero block is not a member header")
    if block[MAGIC_FIELD] != USTAR_MAGIC:
        raise UstarError("not a POSIX ustar header (bad magic)")
    if block[VERSION_FIELD] != USTAR_VERSION:
        raise UstarError("unsupported ustar version")

    recorded = _octal_field(block, CHKSUM_FIELD, MAX_OCTAL_12, "checksum")
    actual = checksum_of(block)
    # Historic writers sometimes stored a signed checksum; accept both
    # encodings but reject every other mismatch outright.
    if recorded != actual and recorded + 0o10000000 != actual:
        raise UstarError(f"checksum mismatch: header={recorded} computed={actual}")

    typeflag = block[TYPEFLAG_OFFSET : TYPEFLAG_OFFSET + 1]
    if typeflag not in (TYPEFLAG_REGULAR, TYPEFLAG_HISTORIC):
        raise UstarError(f"unsupported typeflag {typeflag!r}; only regular files are accepted")

    name = _text_field(block, NAME_FIELD, "name")
    prefix = _text_field(block, PREFIX_FIELD, "prefix")
    if prefix:
        name = f"{prefix}/{name}"
    if not name or name in {".", "/"}:
        raise UstarError("empty member name")
    if "\x00" in name:
        raise UstarError("NUL byte in member name")

    size = _octal_field(block, SIZE_FIELD, MAX_OCTAL_12, "size")
    mode = _octal_field(block, MODE_FIELD, MAX_OCTAL_11, "mode")
    uid = _octal_field(block, UID_FIELD, MAX_OCTAL_12, "uid")
    gid = _octal_field(block, GID_FIELD, MAX_OCTAL_12, "gid")
    mtime = _octal_field(block, MTIME_FIELD, MAX_OCTAL_12, "mtime")
    if _text_field(block, LINKNAME_FIELD, "linkname"):
        raise UstarError("linked archives are not supported")
    return UstarHeader(
        name=name,
        size=size,
        mode=mode,
        uid=uid,
        gid=gid,
        mtime=mtime,
        typeflag=typeflag,
        checksum=recorded,
    )


def _format_octal(value: int, width: int) -> bytes:
    """Render an integer as a NUL-terminated octal header field."""
    if value < 0:
        raise ValueError("negative values cannot be encoded")
    digits = format(value, "o")
    if len(digits) > width - 1:
        raise ValueError(f"value {value} does not fit in {width}-byte octal field")
    return digits.zfill(width - 1).encode("ascii") + b"\x00"


def build_header(name: str, size: int, *, mode: int = 0o644, mtime: int = 0) -> bytes:
    """Build a validated basic ustar header for a regular file.

    Args:
        name: Logical member name; split into prefix/name when long.
        size: Content size in bytes.
        mode: Permission bits to record.
        mtime: Modification time to record.

    Returns:
        A 512-byte header block with a correct checksum.

    Raises:
        ValueError: If the name cannot be represented in a ustar header.
    """
    if not name or "\x00" in name or not name.isascii():
        raise ValueError("member name must be non-empty ASCII without NUL bytes")
    prefix = ""
    short = name
    if len(name) > MAX_NAME_LEN:
        # Find a directory split that fits both fields.  Never split a
        # path component in the middle.
        candidates = [idx for idx, ch in enumerate(name) if ch == "/"]
        for idx in reversed(candidates):
            left, right = name[:idx], name[idx + 1 :]
            if left and len(left) <= MAX_PREFIX_LEN and len(right) <= MAX_NAME_LEN:
                prefix, short = left, right
                break
        if not prefix:
            raise ValueError(f"member name too long for ustar: {name!r}")

    block = bytearray(HEADER_SIZE)
    block[NAME_FIELD] = short.encode("ascii").ljust(NAME_FIELD.stop - NAME_FIELD.start, b"\x00")
    block[MODE_FIELD] = _format_octal(mode & 0o7777, 8)
    block[UID_FIELD] = _format_octal(0, 8)
    block[GID_FIELD] = _format_octal(0, 8)
    block[SIZE_FIELD] = _format_octal(size, 12)
    block[MTIME_FIELD] = _format_octal(mtime, 12)
    block[CHKSUM_FIELD] = b" " * 8
    block[TYPEFLAG_OFFSET] = ord("0")
    block[MAGIC_FIELD] = USTAR_MAGIC.ljust(MAGIC_FIELD.stop - MAGIC_FIELD.start, b"\x00")
    block[VERSION_FIELD] = USTAR_VERSION
    if prefix:
        block[PREFIX_FIELD] = prefix.encode("ascii").ljust(
            PREFIX_FIELD.stop - PREFIX_FIELD.start, b"\x00"
        )
    checksum = sum(block)
    block[CHKSUM_FIELD] = _format_octal(checksum, 8)
    return bytes(block)


def pad_for(size: int) -> int:
    """Number of padding bytes following content of the given size."""
    return (-size) % BLOCK_SIZE


def round_to_block(size: int) -> int:
    """Round a byte count up to the tar block size."""
    return ((size + BLOCK_SIZE - 1) // BLOCK_SIZE) * BLOCK_SIZE
