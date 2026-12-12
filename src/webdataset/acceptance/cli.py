#
# Copyright (c) 2024 NVIDIA CORPORATION. All rights reserved.
# This file is part of the WebDataset library.
# See the LICENSE file for licensing terms (BSD-style).
#

"""Offline acceptance command line entry point.

Example::

    python -m webdataset.acceptance \\
        --shard shard-000=/path/manifest.jsonl=/path/shard.tar \\
        --output-dir /tmp/accepted

Each shard's stream is read exactly once, sequentially and without
seeking.  The output directory receives a good-sample tar plus three
JSON Lines reports (members, samples, output mappings).
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import sys
from dataclasses import dataclass
from typing import BinaryIO, List, Optional, Sequence

from .manifest import ManifestError, parse_manifest
from .packaging import package_samples, write_jsonl
from .query import ReportBundle, explain_member, lookup_output, lookup_source, lookup_source_range
from .verifier import ShardResult, ShardVerifier


@dataclass
class ShardSpec:
    """One (shard id, manifest path, tar stream path) triplet."""

    shard: str
    manifest_path: str
    tar_path: str

    @classmethod
    def parse(cls, text: str) -> "ShardSpec":
        parts = text.split("=", 2)
        if len(parts) != 3 or not all(parts):
            raise argparse.ArgumentTypeError(
                f"--shard expects SHARD=MANIFEST=TAR, got {text!r}"
            )
        return cls(parts[0], parts[1], parts[2])


def _open_tar(path: str) -> BinaryIO:
    """Open a tar input; ``-`` denotes standard input."""
    if path == "-":
        return os.fdopen(os.dup(sys.stdin.buffer.fileno()), "rb", closefd=True)
    return open(path, "rb")


def run_acceptance(
    specs: Sequence[ShardSpec],
    output_dir: str,
    *,
    spool_dir: Optional[str] = None,
    chunk_size: int = 1 << 20,
    output_name: str = "good.tar",
) -> dict:
    """Verify all shards and write the deliverables.

    Manifests are parsed and validated before any tar stream is opened,
    so a bad handover list never consumes a one-shot input.

    Args:
        specs: Ordered shard specifications.
        output_dir: Directory for the good tar and JSONL reports.
        spool_dir: Directory for temporary spool files (defaults to
            ``output_dir``).  Must be on ordinary disk, not tmpfs, when
            running under the memory budget.
        chunk_size: Reusable read buffer size.
        output_name: File name of the good-sample tar.

    Returns:
        A summary dictionary including counters and output paths.
    """
    os.makedirs(output_dir, exist_ok=True)
    spool_dir = spool_dir or output_dir
    os.makedirs(spool_dir, exist_ok=True)

    # Phase 1: validate every manifest while the streams are untouched.
    parsed_manifests = []
    for spec in specs:
        with open(spec.manifest_path, "rb") as handle:
            try:
                parsed_manifests.append(parse_manifest(handle, spec.shard))
            except ManifestError as exc:
                raise ManifestError(f"{spec.manifest_path}: {exc}") from exc

    shard_results: List[ShardResult] = []
    verifiers: List[ShardVerifier] = []
    try:
        # Phase 2: one sequential pass per shard, no seeks.
        for spec, manifest in zip(specs, parsed_manifests):
            stream = _open_tar(spec.tar_path)
            try:
                verifier = ShardVerifier(
                    spec.shard,
                    manifest,
                    stream,
                    spool_dir,
                    chunk_size=chunk_size,
                )
                verifiers.append(verifier)
                shard_results.append(verifier.run())
            finally:
                stream.close()

        # Phase 3: assemble accepted samples from the on-disk spools.
        output_path = os.path.join(output_dir, output_name)
        with open(output_path, "wb") as output:
            package = package_samples(
                output,
                output_path,
                shard_results,
                spool_openers=lambda path: open(path, "rb"),
            )
    finally:
        for verifier in verifiers:
            verifier.close()

    members_path = os.path.join(output_dir, "members.jsonl")
    samples_path = os.path.join(output_dir, "samples.jsonl")
    mapping_path = os.path.join(output_dir, "mappings.jsonl")
    write_jsonl(
        members_path,
        [record.to_json() for shard in shard_results for record in shard.member_records],
    )
    write_jsonl(
        samples_path,
        [record.to_json() for shard in shard_results for record in shard.sample_records],
    )
    write_jsonl(mapping_path, [mapping.to_json() for mapping in package.mappings])

    summary = {
        "output_tar": output_path,
        "members_report": members_path,
        "samples_report": samples_path,
        "mappings_report": mapping_path,
        "shards": [
            {
                "shard": shard.shard,
                "stream_length": shard.stream_length,
                "unregistered_bytes": shard.unregistered_bytes,
            }
            for shard in shard_results
        ],
        "accepted_samples": package.accepted_samples,
        "rejected_samples": package.rejected_samples,
        "output_members": len(package.mappings),
        "output_size": package.output_size,
    }
    return summary


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m webdataset.acceptance",
        description="Offline tar acceptance against handover manifests.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="verify shards and produce the good tar")
    run.add_argument(
        "--shard",
        action="append",
        type=ShardSpec.parse,
        default=[],
        metavar="SHARD=MANIFEST=TAR",
        help="shards to verify; repeat for multiple shards (TAR may be - for stdin)",
    )
    run.add_argument("--job", help="JSON file with a list of shard triplets")
    run.add_argument("--output-dir", required=True, help="directory for deliverables")
    run.add_argument("--spool-dir", help="spool directory (defaults to --output-dir)")
    run.add_argument(
        "--chunk-size", type=int, default=1 << 20, help="read buffer size in bytes"
    )
    run.add_argument("--output-name", default="good.tar", help="good tar file name")
    run.add_argument(
        "--fail-on-reject",
        action="store_true",
        help="exit 2 if any sample is rejected",
    )
    run.add_argument(
        "--print-rss",
        action="store_true",
        help="print peak RSS (KiB on Linux) on stderr for memory budgeting",
    )

    source = sub.add_parser(
        "lookup-source", help="reverse-lookup by source shard and byte position"
    )
    source.add_argument("--members", required=True)
    source.add_argument("--samples", required=True)
    source.add_argument("--mappings", required=True)
    source.add_argument("--shard", required=True)
    source.add_argument("--offset", type=int, required=True, help="header offset")
    source.add_argument("--end", type=int, help="optional content end for range queries")

    out = sub.add_parser(
        "lookup-output", help="reverse-lookup by output tar header offset"
    )
    out.add_argument("--members", required=True)
    out.add_argument("--samples", required=True)
    out.add_argument("--mappings", required=True)
    out.add_argument("--offset", type=int, required=True)
    return parser


def _load_job_specs(path: str) -> List[ShardSpec]:
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, list):
        raise ManifestError("job file must contain a list of shard triplets")
    specs = []
    for row in data:
        if not isinstance(row, dict):
            raise ManifestError("each job row must be an object")
        try:
            specs.append(ShardSpec(row["shard"], row["manifest"], row["tar"]))
        except KeyError as exc:
            raise ManifestError(f"job row missing field {exc}") from exc
    return specs


def _peak_rss_kib() -> int:
    usage = resource.getrusage(resource.RUSAGE_SELF)
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    return int(usage.ru_maxrss) + int(children.ru_maxrss)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry point."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "run":
        specs = list(args.shard)
        if args.job:
            specs.extend(_load_job_specs(args.job))
        if not specs:
            parser.error("at least one --shard or --job is required")
        shard_ids = [spec.shard for spec in specs]
        if len(set(shard_ids)) != len(shard_ids):
            parser.error("shard ids must be unique")
        try:
            summary = run_acceptance(
                specs,
                args.output_dir,
                spool_dir=args.spool_dir,
                chunk_size=args.chunk_size,
                output_name=args.output_name,
            )
        except (ManifestError, OSError) as exc:
            print(f"acceptance failed: {exc}", file=sys.stderr)
            return 1
        print(json.dumps(summary, indent=2, sort_keys=True))
        if args.print_rss:
            print(f"peak_rss_kib={_peak_rss_kib()}", file=sys.stderr)
        if args.fail_on_reject and summary["rejected_samples"]:
            return 2
        return 0

    bundle = ReportBundle.load(args.members, args.samples, args.mappings)
    if args.command == "lookup-source":
        if args.end is not None:
            rows = lookup_source_range(bundle, args.shard, args.offset, args.end)
            payload = [explain_member(bundle, row) for row in rows]
        else:
            row = lookup_source(bundle, args.shard, args.offset)
            payload = explain_member(bundle, row) if row else None
    else:
        payload = lookup_output(bundle, args.offset)
    if payload is None:
        print(json.dumps({"found": False}, sort_keys=True))
        return 3
    print(json.dumps({"found": True, "result": payload}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
