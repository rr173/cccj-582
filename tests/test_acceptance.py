#
# Copyright (c) 2024 NVIDIA CORPORATION. All rights reserved.
# This file is part of the WebDataset library.
# See the LICENSE file for licensing terms (BSD-style).
#

"""End-to-end tests for the offline acceptance pipeline.

The tests are plain functions marked ``quick`` for pytest.  They also run
under the stdlib-only runner ``tests/run_acceptance_tests.py`` in
environments where pytest (or numpy) is not installed.
"""

import os
import subprocess
import sys

try:  # pragma: no cover - exercised when pytest is available
    import pytest
except ImportError:  # pragma: no cover - minimal environments

    class _Marker:
        def __call__(self, *args, **kwargs):
            def decorator(obj):
                return obj

            return decorator

        def __getattr__(self, _name):
            return self

    class _Raises:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return exc_type is not None and issubclass(exc_type, self._expected)

        def __call__(self, expected):
            self._expected = expected
            return self

    pytest = _Marker()
    pytest.raises = _Raises()

from webdataset.acceptance import cli
from webdataset.acceptance.manifest import ManifestError, parse_manifest
from webdataset.acceptance.packaging import output_member_name
from webdataset.acceptance.query import ReportBundle, explain_member, lookup_output
from webdataset.acceptance.ustar import build_header, parse_header
from webdataset.acceptance.verifier import (
    SAMPLE_ACCEPTED,
    SAMPLE_REJECTED,
    STATUS_BAD_HEADER,
    STATUS_DIGEST_MISMATCH,
    STATUS_NAME_MISMATCH,
    STATUS_SIZE_MISMATCH,
    STATUS_TRUNCATED,
    STATUS_VERIFIED,
    ShardVerifier,
)

try:
    from .acceptance_support import (
        OneShotReader,
        TarSpec,
        build_tar,
        digest_hex,
        key_of_member,
        manifest_rows,
        write_jsonl,
    )
except ImportError:  # pragma: no cover - stdlib runner without package context
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from acceptance_support import (  # type: ignore
        OneShotReader,
        TarSpec,
        build_tar,
        digest_hex,
        key_of_member,
        manifest_rows,
        write_jsonl,
    )

pytestmark = pytest.mark.quick


def _run_shard(tmp_path, shard, specs, rows, *, chunk_size=4096, reader_cls=OneShotReader):
    work = str(tmp_path)
    blob, offsets = build_tar(specs)
    manifest_path = write_jsonl(
        os.path.join(work, f"{shard}.manifest.jsonl"), rows
    )
    tar_path = os.path.join(work, f"{shard}.tar")
    with open(tar_path, "wb") as handle:
        handle.write(blob)
    with open(manifest_path, "rb") as handle:
        manifest = parse_manifest(handle, shard)
    verifier = ShardVerifier(
        shard,
        manifest,
        reader_cls(blob),
        work,
        chunk_size=chunk_size,
    )
    try:
        result = verifier.run()
    finally:
        verifier.close()
    return result, blob, offsets


def _status_map(result):
    return {r.entry.member: r.status for r in result.member_records}


def test_all_verified_samples_accepted(tmp_path):
    specs = [
        TarSpec("a.png", b"image-a"),
        TarSpec("a.txt", b"text-a"),
        TarSpec("b.png", b"image-b"),
    ]
    blob, offsets = build_tar(specs)
    rows = manifest_rows("s0", specs, offsets, key_of=key_of_member)
    result, _, _ = _run_shard(tmp_path, "s0", specs, rows)
    assert _status_map(result) == {
        "a.png": STATUS_VERIFIED,
        "a.txt": STATUS_VERIFIED,
        "b.png": STATUS_VERIFIED,
    }
    verdicts = {s.key: s.verdict for s in result.sample_records}
    assert verdicts == {"a": SAMPLE_ACCEPTED, "b": SAMPLE_ACCEPTED}


def test_non_adjacent_components_still_group(tmp_path):
    specs = [
        TarSpec("a.png", b"image-a"),
        TarSpec("b.png", b"image-b"),
        TarSpec("a.txt", b"text-a"),
    ]
    blob, offsets = build_tar(specs)
    rows = manifest_rows("s0", specs, offsets, key_of=key_of_member)
    result, _, _ = _run_shard(tmp_path, "s0", specs, rows)
    assert all(r.status == STATUS_VERIFIED for r in result.member_records)
    sample_a = next(s for s in result.sample_records if s.key == "a")
    assert sample_a.verdict == SAMPLE_ACCEPTED
    assert sorted(sample_a.members) == ["a.png", "a.txt"]


def test_digest_mismatch_rejects_sample_but_keeps_good_member(tmp_path):
    specs = [
        TarSpec("a.png", b"image-a"),
        TarSpec("a.txt", b"text-a"),
    ]
    blob, offsets = build_tar(specs)
    rows = manifest_rows("s0", specs, offsets, key_of=key_of_member)
    rows[1]["digest"]["value"] = "00" * 32  # force digest mismatch on a.txt
    result, _, _ = _run_shard(tmp_path, "s0", specs, rows)
    statuses = _status_map(result)
    assert statuses["a.png"] == STATUS_VERIFIED
    assert statuses["a.txt"] == STATUS_DIGEST_MISMATCH
    sample = next(s for s in result.sample_records if s.key == "a")
    assert sample.verdict == SAMPLE_REJECTED
    assert sample.failed_members == ["a.txt"]
    good = next(r for r in result.member_records if r.entry.member == "a.png")
    assert good.actual_digest == digest_hex(b"image-a")
    assert good.actual_size == len(b"image-a")


def test_name_and_size_mismatch_are_located(tmp_path):
    specs = [
        TarSpec("a.png", b"image-a"),
        TarSpec("a.txt", b"hello"),
    ]
    blob, offsets = build_tar(specs)
    rows = manifest_rows("s0", specs, offsets, key_of=key_of_member)
    rows[0]["member"] = "a.jpg"  # manifest expects a different name
    rows[1]["size"] = 99  # manifest expects a different size
    result, _, _ = _run_shard(tmp_path, "s0", specs, rows)
    statuses = _status_map(result)
    assert statuses["a.jpg"] == STATUS_NAME_MISMATCH
    assert statuses["a.txt"] == STATUS_SIZE_MISMATCH
    name_record = next(r for r in result.member_records if r.entry.member == "a.jpg")
    assert name_record.actual_name == "a.png"
    size_record = next(r for r in result.member_records if r.entry.member == "a.txt")
    assert size_record.actual_size == len(b"hello")


def test_bad_header_does_not_block_later_trusted_offsets(tmp_path):
    specs = [
        TarSpec("bad.png", b"x" * 100, bad_checksum=True),
        TarSpec("good.png", b"good-image"),
        TarSpec("good.txt", b"good-text"),
    ]
    blob, offsets = build_tar(specs)
    rows = manifest_rows("s0", specs, offsets, key_of=key_of_member)
    result, _, _ = _run_shard(tmp_path, "s0", specs, rows, chunk_size=333)
    statuses = _status_map(result)
    assert statuses["bad.png"] == STATUS_BAD_HEADER
    assert statuses["good.png"] == STATUS_VERIFIED
    assert statuses["good.txt"] == STATUS_VERIFIED
    sample_good = next(s for s in result.sample_records if s.key == "good")
    assert sample_good.verdict == SAMPLE_ACCEPTED


def test_truncated_archive_marks_only_tail_members(tmp_path):
    specs = [
        TarSpec("a.png", b"aaaa"),
        TarSpec("b.png", b"b" * 5000),
        TarSpec("b.txt", b"tail-text"),
    ]
    blob, offsets = build_tar(specs)
    cut = offsets["b.txt"] + 512 + 4  # cut inside b.txt content
    truncated = blob[:cut]
    rows = manifest_rows("s0", specs, offsets, key_of=key_of_member)
    manifest_path = write_jsonl(os.path.join(str(tmp_path), "s0.jsonl"), rows)
    with open(manifest_path, "rb") as handle:
        manifest = parse_manifest(handle, "s0")
    verifier = ShardVerifier("s0", manifest, OneShotReader(truncated), str(tmp_path))
    try:
        result = verifier.run()
    finally:
        verifier.close()
    statuses = _status_map(result)
    assert statuses["a.png"] == STATUS_VERIFIED
    assert statuses["b.png"] == STATUS_VERIFIED
    assert statuses["b.txt"] == STATUS_TRUNCATED
    sample_a = next(s for s in result.sample_records if s.key == "a")
    assert sample_a.verdict == SAMPLE_ACCEPTED
    sample_b = next(s for s in result.sample_records if s.key == "b")
    assert sample_b.verdict == SAMPLE_REJECTED


def test_stream_is_never_seeked(tmp_path):
    specs = [TarSpec("a.png", b"x" * 7000), TarSpec("a.txt", b"y")]
    blob, offsets = build_tar(specs)
    rows = manifest_rows("s0", specs, offsets, key_of=key_of_member)
    reader = OneShotReader(blob)
    manifest_path = write_jsonl(os.path.join(str(tmp_path), "m.jsonl"), rows)
    with open(manifest_path, "rb") as handle:
        manifest = parse_manifest(handle, "s0")
    verifier = ShardVerifier("s0", manifest, reader, str(tmp_path), chunk_size=128)
    try:
        verifier.run()
    finally:
        verifier.close()
    assert reader.seek_calls == 0


def test_unsupported_typeflag_and_magic(tmp_path):
    specs = [
        TarSpec("dir.png", b"", typeflag=b"5"),
        TarSpec("gnu.png", b"x", magic=b"ustar "),
    ]
    blob, offsets = build_tar(specs)
    rows = manifest_rows("s0", specs, offsets, key_of=key_of_member)
    result, _, _ = _run_shard(tmp_path, "s0", specs, rows)
    assert _status_map(result) == {
        "dir.png": STATUS_BAD_HEADER,
        "gnu.png": STATUS_BAD_HEADER,
    }


def test_zero_size_member_round_trips(tmp_path):
    import io as _io
    import tarfile

    from webdataset.acceptance.packaging import package_samples

    work = str(tmp_path)
    specs = [TarSpec("empty.lbl", b""), TarSpec("empty.txt", b"note")]
    blob, offsets = build_tar(specs)
    rows = manifest_rows("s0", specs, offsets, key_of=key_of_member)
    write_jsonl(os.path.join(work, "s0.jsonl"), rows)
    with open(os.path.join(work, "s0.jsonl"), "rb") as handle:
        manifest = parse_manifest(handle, "s0")
    verifier = ShardVerifier("s0", manifest, OneShotReader(blob), work)
    try:
        result = verifier.run()
        assert _status_map(result) == {
            "empty.lbl": STATUS_VERIFIED,
            "empty.txt": STATUS_VERIFIED,
        }
        empty = next(r for r in result.member_records if r.entry.member == "empty.lbl")
        assert empty.actual_size == 0 and empty.actual_digest == digest_hex(b"")
        out = _io.BytesIO()
        package = package_samples(
            out, "mem.tar", [result], spool_openers=lambda path: open(path, "rb")
        )
        assert package.accepted_samples == 1
        with tarfile.open(fileobj=_io.BytesIO(out.getvalue())) as tf:
            names = sorted(tf.getnames())
            assert any(n.endswith(".lbl") for n in names)
            empty_member = next(t for t in tf if t.name.endswith(".lbl"))
            assert empty_member.size == 0
    finally:
        verifier.close()


def test_manifest_rejects_duplicate_suffix_and_overlap(tmp_path):
    rows = [
        {"shard": "s0", "key": "a", "member": "a.png", "offset": 0, "size": 10},
        {"shard": "s0", "key": "a", "member": "a2.png", "offset": 2048, "size": 10},
    ]
    path = write_jsonl(os.path.join(str(tmp_path), "dup.jsonl"), rows)
    with open(path, "rb") as handle:
        with pytest.raises(ManifestError):
            parse_manifest(handle, "s0")

    overlap = [
        {"shard": "s0", "key": "a", "member": "a.png", "offset": 0, "size": 10000},
        {"shard": "s0", "key": "b", "member": "b.png", "offset": 512, "size": 10},
    ]
    path = write_jsonl(os.path.join(str(tmp_path), "overlap.jsonl"), overlap)
    with open(path, "rb") as handle:
        with pytest.raises(ManifestError):
            parse_manifest(handle, "s0")


def test_manifest_rejects_member_without_suffix(tmp_path):
    rows = [
        {"shard": "s0", "key": "a", "member": "README", "offset": 0, "size": 10},
    ]
    path = write_jsonl(os.path.join(str(tmp_path), "no-suffix.jsonl"), rows)
    with open(path, "rb") as handle:
        with pytest.raises(ManifestError):
            parse_manifest(handle, "s0")


def test_header_roundtrip_and_long_name():
    block = build_header("dir/sub/name.png", 12345, mode=0o600, mtime=42)
    header = parse_header(block)
    assert header.name == "dir/sub/name.png"
    assert header.size == 12345
    assert header.mode == 0o600
    assert header.mtime == 42
    # Long name splits across prefix (<=155) and name (<=100).
    long_name = "d" * 100 + "/" + "f" * 95 + ".png"
    assert len(long_name.split("/", 1)[1]) == 99
    block = build_header(long_name, 0)
    assert parse_header(block).name == long_name
    with pytest.raises(ValueError):
        build_header("z" * 200, 0)


def test_ustar_cross_compatible_with_tarfile():
    import io
    import tarfile

    members = [
        ("a.png", b"x" * 7, 0o644),
        ("dir/" + "n" * 95 + ".bin", b"y" * 5000, 0o600),
        ("deep/" + "p" * 150 + "/f.dat", b"z", 0o755),
        ("empty.txt", b"", 0o644),
    ]
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, format=tarfile.USTAR_FORMAT, mode="w") as tf:
        for name, data, mode in members:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            info.mode = mode
            info.type = tarfile.REGTYPE
            tf.addfile(info, io.BytesIO(data))
    raw = buf.getvalue()
    with tarfile.open(fileobj=io.BytesIO(raw), format=tarfile.USTAR_FORMAT) as tf:
        for info in tf:
            header = parse_header(raw[info.offset : info.offset + 512])
            assert header.name == info.name
            assert header.size == info.size
            assert header.mode == (info.mode & 0o7777)

    # Headers we build open cleanly in the stdlib, including a prefix split.
    out = io.BytesIO()
    names = ["short.png", "d" * 100 + "/" + "f" * 95 + ".png", "plain.bin"]
    sizes = [12345, 0, 511]
    for i, name in enumerate(names):
        out.write(build_header(name, sizes[i], mode=0o640))
        out.write(bytes([65 + i]) * sizes[i])
        out.write(b"\x00" * (-sizes[i] % 512))
    out.write(b"\x00" * 1024)
    out.seek(0)
    with tarfile.open(fileobj=out) as tf:
        got = [(t.name, t.size, t.mode) for t in tf]
    for i, (name, size, mode) in enumerate(got):
        assert (name, size, mode) == (names[i], sizes[i], 0o640)


def test_historic_null_typeflag_is_regular_file():
    # Old archives use NUL instead of '0' for regular files.
    block = bytearray(build_header("old.png", 3))
    block[156] = 0
    # Recompute the checksum after mutating the type flag byte.
    block[148:156] = b" " * 8
    checksum = sum(block)
    block[148:156] = format(checksum, "o").zfill(7).encode("ascii") + b"\x00"
    header = parse_header(bytes(block))
    assert header.name == "old.png"
    assert header.typeflag == b"\x00"


def test_output_member_name_keeps_suffix():
    assert output_member_name("000000-s0-a", "a.png") == "000000-s0-a.png"
    assert output_member_name("000000-s0-a", "dir/a.bin") == "000000-s0-a.bin"


def test_full_cli_run_and_reverse_lookups(tmp_path):
    out_dir = os.path.join(str(tmp_path), "out")
    specs = [
        TarSpec("a.png", b"image-a"),
        TarSpec("a.txt", b"text-a"),
        TarSpec("bad.png", b"bad", bad_checksum=True),
        TarSpec("bad.txt", b"bad-text"),
    ]
    blob, offsets = build_tar(specs)
    rows = manifest_rows("s0", specs, offsets, key_of=key_of_member)
    manifest_path = write_jsonl(os.path.join(str(tmp_path), "s0.jsonl"), rows)
    tar_path = os.path.join(str(tmp_path), "s0.tar")
    with open(tar_path, "wb") as handle:
        handle.write(blob)

    rc = cli.main(
        [
            "run",
            "--shard",
            f"s0={manifest_path}={tar_path}",
            "--output-dir",
            out_dir,
            "--chunk-size",
            "257",
        ]
    )
    assert rc == 0
    good_tar = os.path.join(out_dir, "good.tar")
    assert os.path.exists(good_tar)

    bundle = ReportBundle.load(
        os.path.join(out_dir, "members.jsonl"),
        os.path.join(out_dir, "samples.jsonl"),
        os.path.join(out_dir, "mappings.jsonl"),
    )
    # Only sample a is delivered.
    assert {s["key"]: s["verdict"] for s in bundle.samples} == {
        "a": SAMPLE_ACCEPTED,
        "bad": SAMPLE_REJECTED,
    }
    assert len(bundle.mappings) == 2

    # Output tar is readable by the standard library and grouped under one key.
    import tarfile

    with tarfile.open(good_tar) as tf:
        names = tf.getnames()
        assert sorted(names) == [
            "000000-s0-a.png",
            "000000-s0-a.txt",
        ]
        extracted = {n: tf.extractfile(n).read() for n in names}
    assert extracted["000000-s0-a.png"] == b"image-a"
    assert extracted["000000-s0-a.txt"] == b"text-a"

    # Source-offset reverse lookup, including a member of a rejected sample.
    good_row = next(
        row for row in bundle.members if row["member"] == "a.png" and row["status"] == STATUS_VERIFIED
    )
    explained = explain_member(bundle, good_row)
    assert explained["sample_verdict"] == SAMPLE_ACCEPTED
    assert explained["output"]["source_header_offset"] == offsets["a.png"]

    bad_txt = next(row for row in bundle.members if row["member"] == "bad.txt")
    bad_explained = explain_member(bundle, bad_txt)
    assert bad_explained["member"]["status"] == STATUS_VERIFIED
    assert bad_explained["sample_verdict"] == SAMPLE_REJECTED
    assert bad_explained["output"] is None

    # Output-offset reverse lookup returns the unique source member.
    mapping = bundle.mappings[0]
    back = lookup_output(bundle, mapping["output_header_offset"])
    assert back["mapping"]["shard"] == "s0"
    assert back["member"]["member"] == mapping["source_member"]


def test_cross_shard_same_key_distinct_and_offset_collision(tmp_path):
    out_dir = os.path.join(str(tmp_path), "out")
    specs = [TarSpec("k.png", b"shard-zero")]
    blob0, offsets0 = build_tar(specs)
    # Second shard reuses the exact same offsets.
    specs1 = [TarSpec("k.png", b"shard-one")]
    blob1, offsets1 = build_tar(specs1)
    assert offsets0["k.png"] == offsets1["k.png"] == 0

    rows0 = manifest_rows("s0", specs, offsets0, key_of=key_of_member)
    rows1 = manifest_rows("s1", specs1, offsets1, key_of=key_of_member)
    m0 = write_jsonl(os.path.join(str(tmp_path), "s0.jsonl"), rows0)
    m1 = write_jsonl(os.path.join(str(tmp_path), "s1.jsonl"), rows1)
    t0 = os.path.join(str(tmp_path), "s0.tar")
    t1 = os.path.join(str(tmp_path), "s1.tar")
    open(t0, "wb").write(blob0)
    open(t1, "wb").write(blob1)

    rc = cli.main(
        [
            "run",
            "--shard",
            f"s0={m0}={t0}",
            "--shard",
            f"s1={m1}={t1}",
            "--output-dir",
            out_dir,
        ]
    )
    assert rc == 0
    bundle = ReportBundle.load(
        os.path.join(out_dir, "members.jsonl"),
        os.path.join(out_dir, "samples.jsonl"),
        os.path.join(out_dir, "mappings.jsonl"),
    )
    new_keys = {m["shard"]: m["new_key"] for m in bundle.mappings}
    assert new_keys["s0"] != new_keys["s1"]
    # Same numeric source offset must map back to two distinct source members.
    rows = [m for m in bundle.mappings if m["source_header_offset"] == 0]
    assert {(r["shard"], r["source_member"]) for r in rows} == {
        ("s0", "k.png"),
        ("s1", "k.png"),
    }
    # Each output offset resolves to exactly one member.
    for mapping in bundle.mappings:
        back = lookup_output(bundle, mapping["output_header_offset"])
        assert back["mapping"]["output_member"] == mapping["output_member"]


def test_stdin_invocation(tmp_path):
    specs = [TarSpec("a.png", b"image-a"), TarSpec("a.txt", b"text-a")]
    blob, offsets = build_tar(specs)
    rows = manifest_rows("s0", specs, offsets, key_of=key_of_member)
    manifest_path = write_jsonl(os.path.join(str(tmp_path), "s0.jsonl"), rows)
    out_dir = os.path.join(str(tmp_path), "accepted")
    src_path = os.path.join(os.getcwd(), "src")
    cmd = [
        sys.executable,
        "-m",
        "webdataset.acceptance",
        "run",
        "--shard",
        f"s0={manifest_path}=-",
        "--output-dir",
        out_dir,
    ]
    existing = os.environ.get("PYTHONPATH", "")
    env = dict(os.environ)
    env["PYTHONPATH"] = src_path + (os.pathsep + existing if existing else "")
    proc = subprocess.run(
        cmd, input=blob, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env, check=False
    )
    assert proc.returncode == 0, proc.stderr.decode()
    assert os.path.exists(os.path.join(out_dir, "good.tar"))


def _prepare_cli_run(tmp_path, shard="s0", specs=None, rows=None):
    specs = specs or [TarSpec("a.png", b"image-a"), TarSpec("a.txt", b"text-a")]
    blob, offsets = build_tar(specs)
    rows = rows if rows is not None else manifest_rows(shard, specs, offsets, key_of=key_of_member)
    base = str(tmp_path)
    manifest_path = write_jsonl(os.path.join(base, f"{shard}.jsonl"), rows)
    tar_path = os.path.join(base, f"{shard}.tar")
    with open(tar_path, "wb") as handle:
        handle.write(blob)
    out_dir = os.path.join(base, f"out-{shard}")
    return manifest_path, tar_path, out_dir, offsets


def test_cli_lookup_commands_and_fail_on_reject(tmp_path):
    manifest_path, tar_path, out_dir, offsets = _prepare_cli_run(tmp_path)
    rc = cli.main(
        ["run", "--shard", f"s0={manifest_path}={tar_path}", "--output-dir", out_dir]
    )
    assert rc == 0
    members = os.path.join(out_dir, "members.jsonl")
    samples = os.path.join(out_dir, "samples.jsonl")
    mappings = os.path.join(out_dir, "mappings.jsonl")

    # Source lookup at a known header offset.
    rc = cli.main(
        [
            "lookup-source",
            "--members", members,
            "--samples", samples,
            "--mappings", mappings,
            "--shard", "s0",
            "--offset", str(offsets["a.png"]),
        ]
    )
    assert rc == 0

    # A content-range query covering both members.
    last = offsets["a.txt"]
    rc = cli.main(
        [
            "lookup-source",
            "--members", members,
            "--samples", samples,
            "--mappings", mappings,
            "--shard", "s0",
            "--offset", "0",
            "--end", str(last + 512 + 6),
        ]
    )
    assert rc == 0

    # Unknown output offset exits with code 3.
    rc = cli.main(
        [
            "lookup-output",
            "--members", members,
            "--samples", samples,
            "--mappings", mappings,
            "--offset", "999999",
        ]
    )
    assert rc == 3

    # A rejected sample forces exit 2 only with --fail-on-reject.
    bad_specs = [TarSpec("x.png", b"x", bad_checksum=True)]
    bad_blob, bad_off = build_tar(bad_specs)
    bad_rows = manifest_rows("sB", bad_specs, bad_off, key_of=key_of_member)
    base = str(tmp_path)
    bad_manifest = write_jsonl(os.path.join(base, "sB.jsonl"), bad_rows)
    bad_tar = os.path.join(base, "sB.tar")
    with open(bad_tar, "wb") as handle:
        handle.write(bad_blob)
    bad_out = os.path.join(base, "out-bad")
    assert cli.main(["run", "--shard", f"sB={bad_manifest}={bad_tar}", "--output-dir", bad_out]) == 0
    rc = cli.main(
        [
            "run",
            "--shard",
            f"sB={bad_manifest}={bad_tar}",
            "--output-dir",
            os.path.join(base, "out-bad2"),
            "--fail-on-reject",
        ]
    )
    assert rc == 2


def test_unregistered_members_are_ignored(tmp_path):
    # Manifest only lists sample a; an unlisted member sits between parts.
    specs = [
        TarSpec("a.png", b"image-a"),
        TarSpec("extra.log", b"not in manifest"),
        TarSpec("a.txt", b"text-a"),
    ]
    blob, offsets = build_tar(specs)
    listed = [s for s in specs if s.name != "extra.log"]
    rows = manifest_rows("s0", listed, offsets, key_of=key_of_member)
    manifest_path = write_jsonl(os.path.join(str(tmp_path), "full.jsonl"), rows)
    with open(manifest_path, "rb") as handle:
        manifest = parse_manifest(handle, "s0")
    verifier = ShardVerifier("s0", manifest, OneShotReader(blob), str(tmp_path))
    try:
        full_result = verifier.run()
    finally:
        verifier.close()
    assert all(r.status == STATUS_VERIFIED for r in full_result.member_records)
    assert full_result.unregistered_bytes > 0
    assert {r.entry.member for r in full_result.member_records} == {"a.png", "a.txt"}
