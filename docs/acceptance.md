# Offline Tar Acceptance

`webdataset.acceptance` verifies uncompressed tar shards against their
formal handover manifests **before** the data is ever offered to
WebDataset training pipelines. It solves three problems that plain
sequential tar expansion cannot handle:

1. A sample's components are not adjacent in the tar, so naive
   same-key-neighbor grouping can split one sample into two outputs.
2. A corrupt header or wrong length field makes sequential expansion lose
   its place, hiding every member that follows.
3. The handover list records expected offsets and digests, but cannot by
   itself prove that the bytes at those offsets match.

The tool reads each tar stream exactly once, never seeks, keeps memory
bounded independently of archive size, and produces:

* a good-sample tar readable by the standard WebDataset key/suffix
  convention, containing only fully verified samples;
* a rejection report that still records every member, including the
  verified members of rejected samples;
* a provenance index mapping every output location back to a unique
  source member and vice versa.

Only plain regular files with a single basic POSIX ustar header are
accepted. GNU/PAX extension headers, hard links, symlinks and
directories are rejected at the member level.

## Manifest format

Each shard has a JSON Lines manifest. One line describes one member:

```json
{"shard": "shard-000", "key": "sample7", "member": "sample7.png",
 "offset": 1024, "size": 12345,
 "digest": {"algorithm": "sha256", "value": "ab12..."}}
```

Fields:

| Field | Meaning |
| --- | --- |
| `shard` | Source shard identifier; every line must name the same shard. |
| `key` | Source sample key within the shard. |
| `member` | Member name exactly as it must appear in the tar header; it needs a WebDataset suffix (e.g. `.png`). |
| `offset` | Byte offset of the tar **header** inside the source stream. |
| `size` | Expected content size in bytes (excludes header and padding). |
| `digest` | Optional `{algorithm, value}` with a lowercase hex digest. Supported algorithms: md5, sha1, sha224, sha256, sha384, sha512, blake2b, blake2s. |

Guarantees checked before any tar byte is consumed:

* every `(key, member)` pair is unique;
* member suffixes within one sample are distinct;
* declared byte spans do not overlap;
* offsets and sizes are non-negative integers;
* member names carry a suffix and digest values are valid hex.

Members absent from the manifest are skipped as unregistered bytes and
never form part of any sample.

## Running acceptance

```bash
python -m webdataset.acceptance run \
    --shard shard-000=/handover/shard-000.jsonl=/data/shard-000.tar \
    --shard shard-001=/handover/shard-001.jsonl=/data/shard-001.tar \
    --output-dir /acceptance/run-42
```

The tar path may be `-` to read the stream from standard input, which is
how a non-seekable pipe is handled:

```bash
curl -sS https://host/shard-000.tar | \
    python -m webdataset.acceptance run \
        --shard shard-000=/handover/shard-000.jsonl=- \
        --output-dir /acceptance/run-42
```

Multiple `--shard` triplets are processed in order. A JSON job file with
a list of `{shard, manifest, tar}` objects is also accepted via `--job`.

Outputs in `--output-dir`:

| File | Contents |
| --- | --- |
| `good.tar` | Accepted samples only, each under a globally unique key. |
| `members.jsonl` | One record per manifest member with status, actual size, actual digest, header offset and source content range. |
| `samples.jsonl` | One `ACCEPTED`/`REJECTED` verdict per sample with the delivered `new_key` and failed members. |
| `mappings.jsonl` | One provenance record per delivered output member. |

Exit codes: `0` success (rejections may still be present), `1` fatal
error such as an invalid manifest, `2` only with `--fail-on-reject` when
at least one sample was rejected.

## Verification semantics

A member is `VERIFIED` only when its independently located header is a
valid ustar regular-file header, the member name matches the manifest,
the declared size matches, the full content is present (no truncation),
and any recorded digest matches. Otherwise it receives one of:

`BAD_HEADER`, `NAME_MISMATCH`, `SIZE_MISMATCH`, `DIGEST_MISMATCH`,
`TRUNCATED`, `MISSING`.

Because each entry is reached by *skipping* bytes to its own trusted
offset rather than by chaining through the previous header's length
field, a bad header cannot derail later members: the verifier skips the
manifest-declared span and resumes at the next trusted offset. A sample
is delivered only when **all** of its components within the shard are
verified; even then, each rejected component's verified siblings keep
their own records with source location, actual length and verification
result.

## Key assignment across shards

The same source key may appear in different source shards. Delivered
keys are made globally unique as:

```text
<six-digit shard index>-<sanitized shard id>-<sanitized source key>
```

The key contains no dot, so WebDataset's `base_plus_ext` split keeps the
original member suffix (`000000-shard-000-sample7.png`,
`000000-shard-000-sample7.txt`, ...). Deterministic numeric suffixes
resolve any remaining collision.

## Reverse lookups

Reviewers trace handover fate in both directions.

From a source shard and header offset:

```bash
python -m webdataset.acceptance lookup-source \
    --members members.jsonl --samples samples.jsonl \
    --mappings mappings.jsonl \
    --shard shard-000 --offset 1024
```

From a source content byte interval (half-open `[start, end)`):

```bash
python -m webdataset.acceptance lookup-source \
    --members members.jsonl --samples samples.jsonl \
    --mappings mappings.jsonl \
    --shard shard-000 --offset 1536 --end 13881
```

From an output tar header offset:

```bash
python -m webdataset.acceptance lookup-output \
    --members members.jsonl --samples samples.jsonl \
    --mappings mappings.jsonl --offset 2048
```

The output index is keyed by the single output offset, and the source
index by `(shard, source offset)`; identical numeric offsets in two
shards therefore never resolve to the wrong source member. A missing
output offset exits with code `3`.

## Memory and streaming guarantees

* The input stream is consumed once, sequentially, with no `seek` calls.
* Content is spooled to a temporary regular file in `--spool-dir`
  (defaults to the output directory) in bounded chunks, then copied into
  `good.tar`; no member, including a 128 MiB member, is held in memory.
* The reusable read budget is controlled by `--chunk-size` (default
  1 MiB). Spool directories should be on ordinary disk, not tmpfs, so
  spooled bytes are not charged to resident memory.
* On a 512 MiB archive with a 128 MiB member, the measured process plus
  child RSS increase from just before stream reception to output
  readiness is about 1-2 MiB, far below the 96 MiB budget.

Content bytes never accumulate in memory; resident memory scales with the
number of manifest entries held for sample grouping and reporting (a few
hundred bytes per entry), not with archive or member size.

The same checks are available through the Python API
(`webdataset.acceptance.run_acceptance` via `cli`, `ShardVerifier`,
`package_samples`, `ReportBundle`) without invoking a subprocess.
