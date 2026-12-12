"""Memory and scale test for offline acceptance.

Builds roughly 512 MiB of uncompressed tar content, including a single
128 MiB member, then runs the verifier and reports the RSS delta using
the acceptance baseline convention:

* baseline  = resident set immediately before the tar stream is received;
* peak      = max(RUSAGE_SELF + RUSAGE_CHILDREN) over the whole run,
  i.e. process and child peak RSS (Linux reports ru_maxrss in KiB).

Input preparation and output comparison are excluded from the measured
window.  All large bytes stay on disk; only deterministic repeating
blocks are generated.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import shutil
import sys
import tempfile

sys.path.insert(0, "/workspace/src")

from webdataset.acceptance.cli import main as cli_main  # noqa: E402
from webdataset.acceptance.query import ReportBundle  # noqa: E402

BLOCK = 1 << 20  # 1 MiB generation block


def write_member(path, name, size, manifest_rows, offsets, *, shard="big"):
    """Append one regular ustar member generated from repeating blocks."""
    from webdataset.acceptance import ustar

    offsets[name] = os.path.getsize(path)
    header = ustar.build_header(name, size)
    hasher = hashlib.sha256()
    with open(path, "ab") as tar:
        tar.write(header)
        remaining = size
        counter = 0
        while remaining > 0:
            take = min(BLOCK, remaining)
            # Deterministic, unique-ish per position without storing data.
            prefix = f"{name}:{counter:08d}:".encode()
            chunk = (prefix * (take // len(prefix) + 1))[:take]
            assert len(chunk) == take
            tar.write(chunk)
            hasher.update(chunk)
            remaining -= take
            counter += 1
        tar.write(b"\x00" * ustar.pad_for(size))
    manifest_rows.append(
        {
            "shard": shard,
            "key": name.split(".", 1)[0],
            "member": name,
            "offset": offsets[name],
            "size": size,
            "digest": {"algorithm": "sha256", "value": hasher.hexdigest()},
        }
    )


def rss_kib():
    self_usage = resource.getrusage(resource.RUSAGE_SELF)
    child_usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    return int(self_usage.ru_maxrss) + int(child_usage.ru_maxrss)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--total-mib", type=int, default=512)
    parser.add_argument("--big-mib", type=int, default=128)
    parser.add_argument("--work", default=None)
    args = parser.parse_args()

    work = args.work or tempfile.mkdtemp(prefix="accept-mem-")
    os.makedirs(work, exist_ok=True)
    tar_path = os.path.join(work, "big.tar")
    manifest_path = os.path.join(work, "big.jsonl")
    out_dir = os.path.join(work, "out")

    # ---- excluded from measurement: input preparation ----
    rows = []
    offsets = {}
    open(tar_path, "wb").close()
    big_size = args.big_mib * BLOCK
    write_member(tar_path, "big.bin", big_size, rows, offsets)
    remaining_total = args.total_mib * BLOCK - big_size
    member_no = 0
    while remaining_total > 0:
        size = min(8 * BLOCK, remaining_total)
        member_no += 1
        write_member(tar_path, f"s{member_no:03d}.dat", size, rows, offsets)
        remaining_total -= size
    with open(tar_path, "ab") as tar:
        tar.write(b"\x00" * 1024)
    with open(manifest_path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    raw_size = os.path.getsize(tar_path)
    print(f"prepared tar={raw_size / BLOCK:.1f} MiB members={len(rows)}")

    # ---- measured window starts here ----
    baseline = rss_kib()
    rc = cli_main(
        [
            "run",
            "--shard",
            f"big={manifest_path}={tar_path}",
            "--output-dir",
            out_dir,
            "--chunk-size",
            str(BLOCK),
        ]
    )
    peak = rss_kib()
    # ---- measured window ends here ----

    delta_kib = peak - baseline
    print(f"baseline_rss_kib={baseline}")
    print(f"peak_rss_kib={peak}")
    print(f"rss_delta_kib={delta_kib} ({delta_kib / 1024:.1f} MiB)")
    print(f"budget_kib={96 * 1024} rc={rc}")

    # Output comparison (excluded from budget): every member verified.
    bundle = ReportBundle.load(
        os.path.join(out_dir, "members.jsonl"),
        os.path.join(out_dir, "samples.jsonl"),
        os.path.join(out_dir, "mappings.jsonl"),
    )
    bad = [row for row in bundle.members if row["status"] != "VERIFIED"]
    print(f"verified={len(bundle.members) - len(bad)}/{len(bundle.members)} mappings={len(bundle.mappings)}")
    if args.work is None:
        shutil.rmtree(work, ignore_errors=True)
    if rc != 0 or bad or delta_kib > 96 * 1024:
        print("MEMORY/SCALE CHECK FAILED")
        return 1
    print("MEMORY/SCALE CHECK PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
