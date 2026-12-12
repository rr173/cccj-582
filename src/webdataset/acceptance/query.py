#
# Copyright (c) 2024 NVIDIA CORPORATION. All rights reserved.
# This file is part of the WebDataset library.
# See the LICENSE file for licensing terms (BSD-style).
#

"""Reverse lookups over acceptance report files.

Reviewers trace a member in either direction:

* source shard + byte interval -> what happened to that member and where
  it landed in the delivered tar (if it did);
* output tar position -> the unique source member, even when two shards
  recorded the same numeric offsets.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


@dataclass
class ReportBundle:
    """In-memory index built from the three report JSONL files."""

    members: List[dict]
    samples: List[dict]
    mappings: List[dict]
    by_source_offset: Dict[Tuple[str, int], dict]
    by_output_offset: Dict[int, dict]
    mapping_by_source: Dict[Tuple[str, int], dict]
    sample_index: Dict[Tuple[str, str], dict]

    @classmethod
    def load(cls, members_path: str, samples_path: str, mapping_path: str) -> "ReportBundle":
        """Load and index the three report files."""
        members = _read_jsonl(members_path)
        samples = _read_jsonl(samples_path)
        mappings = _read_jsonl(mapping_path)
        by_source_offset = {(row["shard"], row["header_offset"]): row for row in members}
        by_output_offset = {row["output_header_offset"]: row for row in mappings}
        mapping_by_source = {
            (row["shard"], row["source_header_offset"]): row for row in mappings
        }
        sample_index = {(row["shard"], row["key"]): row for row in samples}
        return cls(
            members=members,
            samples=samples,
            mappings=mappings,
            by_source_offset=by_source_offset,
            by_output_offset=by_output_offset,
            mapping_by_source=mapping_by_source,
            sample_index=sample_index,
        )


def _read_jsonl(path: str) -> List[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def lookup_source(
    bundle: ReportBundle, shard: str, header_offset: int
) -> Optional[dict]:
    """Find the member record for a source shard and header offset."""
    return bundle.by_source_offset.get((shard, header_offset))


def lookup_source_range(bundle: ReportBundle, shard: str, start: int, end: int) -> List[dict]:
    """Find members whose source content range overlaps [start, end)."""
    hits = []
    for row in bundle.members:
        if row["shard"] != shard:
            continue
        range_start, range_end = row["content_range"]
        if range_start < end and start < range_end:
            hits.append(row)
    return hits


def lookup_output(bundle: ReportBundle, output_offset: int) -> Optional[dict]:
    """Find the unique source member for an output tar header offset."""
    mapping = bundle.by_output_offset.get(output_offset)
    if mapping is None:
        return None
    member = bundle.by_source_offset.get(
        (mapping["shard"], mapping["source_header_offset"])
    )
    return {"mapping": mapping, "member": member}


def explain_member(bundle: ReportBundle, member_row: dict) -> dict:
    """Attach sample verdict and output mapping to a member record."""
    sample = bundle.sample_index.get((member_row["shard"], member_row["key"]))
    mapping = bundle.mapping_by_source.get(
        (member_row["shard"], member_row["header_offset"])
    )
    return {
        "member": member_row,
        "sample_verdict": sample["verdict"] if sample else None,
        "new_key": sample["new_key"] if sample else None,
        "output": mapping,
    }
