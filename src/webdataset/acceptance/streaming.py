#
# Copyright (c) 2024 NVIDIA CORPORATION. All rights reserved.
# This file is part of the WebDataset library.
# See the LICENSE file for licensing terms (BSD-style).
#

"""Single-pass streaming primitives for tar acceptance.

The input stream is never seeked and never buffered in full: each read
uses a bounded fresh buffer, and content is either hashed in place or
streamed straight to a spool file.  Steady-state memory is therefore
independent of both archive and member size.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import BinaryIO, Callable, Optional

from . import ustar

DEFAULT_CHUNK_SIZE = 1 << 20  # 1 MiB upper bound per read


class StreamReader:
    """Sequential reader over a non-seekable binary stream.

    Each read uses a fresh fixed-size buffer: the steady state allocation
    is one chunk per read and never grows with the archive size.  Fresh
    buffers also guarantee that short reads cannot leak stale bytes into
    the next header.
    """

    def __init__(self, stream: BinaryIO, *, chunk_size: int = DEFAULT_CHUNK_SIZE):
        """Create a reader.

        Args:
            stream: A binary stream supporting ``read``; seek is not used.
            chunk_size: Maximum size of each read buffer.
        """
        self._stream = stream
        self._chunk_size = chunk_size
        self._pos = 0
        self._eof = False

    @property
    def position(self) -> int:
        """Number of bytes consumed from the stream so far."""
        return self._pos

    @property
    def eof(self) -> bool:
        """Whether the underlying stream has returned an empty read."""
        return self._eof

    def read_exact(self, size: int) -> Optional[bytes]:
        """Read exactly ``size`` bytes.

        Args:
            size: Number of bytes required.

        Returns:
            The bytes, or None if the stream ended before ``size`` bytes.
        """
        if size == 0:
            return b""
        chunks = []
        remaining = size
        while remaining > 0:
            want = min(remaining, self._chunk_size)
            data = self._read_bytes(want)
            if data is None:
                self._eof = True
                return None
            chunks.append(data)
            remaining -= len(data)
        return b"".join(chunks)

    def skip(self, size: int) -> int:
        """Discard up to ``size`` bytes.

        Args:
            size: Number of bytes to skip.

        Returns:
            The number of bytes actually skipped; less than ``size`` at EOF.
        """
        remaining = size
        while remaining > 0:
            want = min(remaining, self._chunk_size)
            data = self._read_bytes(want)
            if data is None:
                self._eof = True
                break
            remaining -= len(data)
        return size - remaining

    def pump(
        self,
        size: int,
        *,
        sink: Optional[BinaryIO] = None,
        hasher: Optional["hashlib._Hash"] = None,
        on_chunk: Optional[Callable[[bytes], None]] = None,
    ) -> int:
        """Stream exactly ``size`` content bytes through callbacks.

        Bytes are read into bounded fresh buffers and never accumulated.
        A short read reports truncation via the return value.

        Args:
            size: Number of content bytes expected.
            sink: Optional spool file receiving every byte.
            hasher: Optional digest updated with every byte.
            on_chunk: Optional callback observing every byte chunk.

        Returns:
            The number of bytes actually read (less than ``size`` at EOF).
        """
        written = 0
        remaining = size
        while remaining > 0:
            want = min(remaining, self._chunk_size)
            data = self._read_bytes(want)
            if data is None:
                self._eof = True
                break
            if sink is not None:
                sink.write(data)
            if hasher is not None:
                hasher.update(data)
            if on_chunk is not None:
                on_chunk(data)
            written += len(data)
            remaining -= len(data)
        return written

    def _read_bytes(self, want: int) -> Optional[bytes]:
        """Read up to ``want`` bytes from the stream.

        A fresh buffer is used per read so retained chunks can never alias
        later reads, and a short read cannot leave stale tail bytes in the
        next header.  The buffer is bounded by ``chunk_size``.
        """
        if want > self._chunk_size:
            want = self._chunk_size
        readinto = getattr(self._stream, "readinto", None)
        if readinto is not None:
            buf = bytearray(want)
            got = readinto(buf)
            if got is None:
                got = 0
            if got == 0:
                return None
            data = bytes(buf[:got])
        else:
            data = self._stream.read(want)
            got = len(data)
            if got == 0:
                return None
        self._pos += got
        return data


@dataclass
class ContentResult:
    """Outcome of streaming one member's content.

    Attributes:
        size: Number of content bytes actually read.
        digest: Hex digest computed over the content, or None if no digest
            algorithm was requested.
        truncated: True if the stream ended before the declared size.
        spool_start: Offset within the spool file, when content was spooled.
    """

    size: int
    digest: Optional[str]
    truncated: bool
    spool_start: Optional[int] = None


def stream_content(
    reader: StreamReader,
    size: int,
    *,
    algorithm: Optional[str],
    sink: Optional[BinaryIO] = None,
) -> ContentResult:
    """Read one member's content plus its tar padding.

    Args:
        reader: The sequential stream reader.
        size: Declared content size.
        algorithm: Digest algorithm name (e.g. ``"sha256"``), or None to
            skip hashing.
        sink: Optional spool file receiving the content bytes.

    Returns:
        The observed size, digest and truncation status.
    """
    hasher = hashlib.new(algorithm) if algorithm else None
    spool_start = sink.tell() if sink is not None else None
    got = reader.pump(size, sink=sink, hasher=hasher)
    truncated = got < size
    if not truncated:
        padding = ustar.pad_for(size)
        if padding:
            skipped = reader.skip(padding)
            if skipped < padding:
                truncated = True
    return ContentResult(
        size=got,
        digest=hasher.hexdigest() if hasher is not None else None,
        truncated=truncated,
        spool_start=spool_start,
    )
