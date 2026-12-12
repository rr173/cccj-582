"""Stdlib-only smoke test for the acceptance package (no pytest needed)."""

import hashlib
import json
import os
import shutil
import sys
import tarfile
import tempfile

sys.path.insert(0, "/workspace/src")

from webdataset.acceptance import cli  # noqa: E402
from webdataset.acceptance.manifest import parse_manifest  # noqa: E402
from webdataset.acceptance.query import ReportBundle, explain_member, lookup_output  # noqa: E402
from webdataset.acceptance.verifier import (  # noqa: E402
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

sys.path.insert(0, "/workspace/tests")
from acceptance_support import (  # noqa: E402
    OneShotReader,
    TarSpec,
    build_tar,
    digest_hex,
    key_of_member,
    manifest_rows,
    write_jsonl,
)

FAILURES = []


def check(name, cond, detail=""):
    if cond:
        print(f"PASS {name}")
    else:
        FAILURES.append((name, detail))
        print(f"FAIL {name} {detail}")


def verify_shard(work, shard, specs, rows, blob, chunk_size=4096, reader_cls=OneShotReader):
    mpath = write_jsonl(os.path.join(work, f"{shard}.jsonl"), rows)
    with open(mpath, "rb") as handle:
        manifest = parse_manifest(handle, shard)
    verifier = ShardVerifier(shard, manifest, reader_cls(blob), work, chunk_size=chunk_size)
    try:
        return verifier.run()
    finally:
        verifier.close()


def main():
    work = tempfile.mkdtemp(prefix="accept-smoke-")
    try:
        # 1. happy path + non-adjacent components
        specs = [
            TarSpec("a.png", b"image-a"),
            TarSpec("b.png", b"image-b"),
            TarSpec("a.txt", b"text-a"),
        ]
        blob, offsets = build_tar(specs)
        rows = manifest_rows("s0", specs, offsets, key_of=key_of_member)
        result = verify_shard(work, "s0", specs, rows, blob)
        statuses = {r.entry.member: r.status for r in result.member_records}
        check("non_adjacent_verified", all(s == STATUS_VERIFIED for s in statuses.values()), statuses)
        verdicts = {s.key: s.verdict for s in result.sample_records}
        check("non_adjacent_sample_a", verdicts["a"] == SAMPLE_ACCEPTED, verdicts)

        # 2. digest mismatch keeps good member record but rejects sample
        specs = [TarSpec("a.png", b"image-a"), TarSpec("a.txt", b"text-a")]
        blob, offsets = build_tar(specs)
        rows = manifest_rows("s0", specs, offsets, key_of=key_of_member)
        rows[1]["digest"]["value"] = "00" * 32
        result = verify_shard(work, "s0", specs, rows, blob)
        statuses = {r.entry.member: r.status for r in result.member_records}
        check("digest_mismatch", statuses == {"a.png": STATUS_VERIFIED, "a.txt": STATUS_DIGEST_MISMATCH}, statuses)
        good = next(r for r in result.member_records if r.entry.member == "a.png")
        check(
            "good_member_kept",
            good.actual_digest == digest_hex(b"image-a") and good.actual_size == 7,
        )

        # 3. name/size mismatch location
        specs = [TarSpec("a.png", b"image-a"), TarSpec("a.txt", b"hello")]
        blob, offsets = build_tar(specs)
        rows = manifest_rows("s0", specs, offsets, key_of=key_of_member)
        rows[0]["member"] = "a.jpg"
        rows[1]["size"] = 99
        result = verify_shard(work, "s0", specs, rows, blob)
        statuses = {r.entry.member: r.status for r in result.member_records}
        check("name_size_mismatch", statuses == {"a.jpg": STATUS_NAME_MISMATCH, "a.txt": STATUS_SIZE_MISMATCH}, statuses)

        # 4. bad header recovery at later trusted offsets
        specs = [
            TarSpec("bad.png", b"x" * 100, bad_checksum=True),
            TarSpec("good.png", b"good-image"),
            TarSpec("good.txt", b"good-text"),
        ]
        blob, offsets = build_tar(specs)
        rows = manifest_rows("s0", specs, offsets, key_of=key_of_member)
        result = verify_shard(work, "s0", specs, rows, blob, chunk_size=333)
        statuses = {r.entry.member: r.status for r in result.member_records}
        check(
            "bad_header_recovery",
            statuses == {"bad.png": STATUS_BAD_HEADER, "good.png": STATUS_VERIFIED, "good.txt": STATUS_VERIFIED},
            statuses,
        )

        # 5. truncation inside tail member
        specs = [TarSpec("a.png", b"aaaa"), TarSpec("b.png", b"b" * 5000), TarSpec("b.txt", b"tail")]
        blob, offsets = build_tar(specs)
        cut = offsets["b.txt"] + 512 + 2
        rows = manifest_rows("s0", specs, offsets, key_of=key_of_member)
        result = verify_shard(work, "s0", specs, rows, blob[:cut])
        statuses = {r.entry.member: r.status for r in result.member_records}
        check(
            "truncation_tail",
            statuses == {"a.png": STATUS_VERIFIED, "b.png": STATUS_VERIFIED, "b.txt": STATUS_TRUNCATED},
            statuses,
        )

        # 6. never seek
        specs = [TarSpec("a.png", b"x" * 7000), TarSpec("a.txt", b"y")]
        blob, offsets = build_tar(specs)
        rows = manifest_rows("s0", specs, offsets, key_of=key_of_member)
        reader = OneShotReader(blob)
        mpath = write_jsonl(os.path.join(work, "noseek.jsonl"), rows)
        with open(mpath, "rb") as handle:
            manifest = parse_manifest(handle, "s0")
        v = ShardVerifier("s0", manifest, reader, work, chunk_size=128)
        try:
            v.run()
        finally:
            v.close()
        check("no_seek", reader.seek_calls == 0)

        # 7. full CLI run across two shards with same offsets + reverse lookup
        out_dir = os.path.join(work, "out")
        shard_specs = [[TarSpec("k.png", b"zero")], [TarSpec("k.png", b"one")]]
        spec_args = []
        for idx, ss in enumerate(shard_specs):
            b, off = build_tar(ss)
            rr = manifest_rows(f"s{idx}", ss, off, key_of=key_of_member)
            mp = write_jsonl(os.path.join(work, f"s{idx}.jsonl"), rr)
            tp = os.path.join(work, f"s{idx}.tar")
            with open(tp, "wb") as h:
                h.write(b)
            spec_args.append(f"s{idx}={mp}={tp}")
        argv = ["run", "--output-dir", out_dir]
        for arg in spec_args:
            argv += ["--shard", arg]
        rc = cli.main(argv)
        check("cli_rc", rc == 0, str(rc))
        bundle = ReportBundle.load(
            os.path.join(out_dir, "members.jsonl"),
            os.path.join(out_dir, "samples.jsonl"),
            os.path.join(out_dir, "mappings.jsonl"),
        )
        new_keys = {m["shard"]: m["new_key"] for m in bundle.mappings}
        check("cross_shard_distinct_keys", new_keys["s0"] != new_keys["s1"], new_keys)
        same_offset = [m for m in bundle.mappings if m["source_header_offset"] == 0]
        check("offset_collision_resolved", len({(m["shard"]) for m in same_offset}) == 2)
        for mapping in bundle.mappings:
            back = lookup_output(bundle, mapping["output_header_offset"])
            assert back["mapping"]["output_member"] == mapping["output_member"]
        check("output_lookup_unique", True)
        with tarfile.open(os.path.join(out_dir, "good.tar")) as tf:
            names = sorted(tf.getnames())
            data = {n: tf.extractfile(n).read() for n in names}
        check("tarfile_readable", len(names) == 2 and set(data.values()) == {b"zero", b"one"}, names)
        check(
            "wds_key_suffix",
            all(n.split(".", 1)[0].count(".") == 0 and n.endswith(".png") for n in names),
            names,
        )
        print("output members:", names)

        # 8. source range lookup returns rejected sample's good member
        specs = [TarSpec("bad.png", b"bad", bad_checksum=True), TarSpec("bad.txt", b"text")]
        blob, offsets = build_tar(specs)
        rows = manifest_rows("sX", specs, offsets, key_of=key_of_member)
        out2 = os.path.join(work, "out2")
        mp = write_jsonl(os.path.join(work, "sX.jsonl"), rows)
        tp = os.path.join(work, "sX.tar")
        with open(tp, "wb") as h:
            h.write(blob)
        rc = cli.main(["run", "--shard", f"sX={mp}={tp}", "--output-dir", out2])
        check("reject_rc_zero", rc == 0)
        b2 = ReportBundle.load(
            os.path.join(out2, "members.jsonl"),
            os.path.join(out2, "samples.jsonl"),
            os.path.join(out2, "mappings.jsonl"),
        )
        row = next(r for r in b2.members if r["member"] == "bad.txt")
        explained = explain_member(b2, row)
        check(
            "rejected_sample_good_member_trace",
            explained["member"]["status"] == STATUS_VERIFIED
            and explained["sample_verdict"] == SAMPLE_REJECTED
            and explained["output"] is None,
            explained,
        )
    finally:
        shutil.rmtree(work, ignore_errors=True)

    if FAILURES:
        print(f"\n{len(FAILURES)} FAILURE(S)")
        for name, detail in FAILURES:
            print(" -", name, detail)
        sys.exit(1)
    print("\nALL SMOKE CHECKS PASSED")


if __name__ == "__main__":
    main()
