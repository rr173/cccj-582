#
# Copyright (c) 2024 NVIDIA CORPORATION. All rights reserved.
# This file is part of the WebDataset library.
# See the LICENSE file for licensing terms (BSD-style).
#

"""Offline acceptance tooling for uncompressed WebDataset tar shards.

The package verifies tar members against handover manifests in a single
sequential pass, emits a tar of fully verified samples, and records full
provenance so every output byte can be traced back to a unique source
member and vice versa.

Only the Python standard library is required, so the subpackage can be
imported standalone even when the full WebDataset dependency set is not
installed.
"""

from .manifest import ManifestEntry, ManifestError, parse_manifest, split_wds_name
from .packaging import OutputMapping, PackageResult, package_samples
from .query import ReportBundle, lookup_output, lookup_source, lookup_source_range
from .streaming import StreamReader, stream_content
from .ustar import UstarError, UstarHeader, build_header, parse_header
from .verifier import (
    SAMPLE_ACCEPTED,
    SAMPLE_REJECTED,
    MemberRecord,
    SampleRecord,
    ShardResult,
    ShardVerifier,
)

__all__ = [
    "ManifestEntry",
    "ManifestError",
    "MemberRecord",
    "OutputMapping",
    "PackageResult",
    "ReportBundle",
    "SAMPLE_ACCEPTED",
    "SAMPLE_REJECTED",
    "SampleRecord",
    "ShardResult",
    "ShardVerifier",
    "StreamReader",
    "UstarError",
    "UstarHeader",
    "build_header",
    "lookup_output",
    "lookup_source",
    "lookup_source_range",
    "package_samples",
    "parse_header",
    "parse_manifest",
    "split_wds_name",
    "stream_content",
]
