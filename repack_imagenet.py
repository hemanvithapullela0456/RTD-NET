"""
repack_imagenet.py  --  shuffle the ImageNet parquet shards once, on disk
=========================================================================
The 256px mirror ships LABEL-SORTED: every row group holds exactly one class
and each shard spans only ~19 consecutive classes (verified: shard 0 covers
labels 0..18, group 0 is 100 rows all of label 0). Reading it in any
sequential or group-shuffled order therefore produces single-class batches,
which destroys BatchNorm statistics.

Two ways out: keep a huge in-memory shuffle buffer every epoch, or pay once to
shuffle on disk. This does the latter -- a standard two-pass external shuffle
-- because a multi-day pretrain reads the data hundreds of times and RAM
during training is better spent on batch size.

    pass 1  scatter: stream the input, send each row to a random bucket,
            flushing to part files whenever the in-memory budget is hit.
    pass 2  gather:  load each bucket, shuffle it in memory, write the final
            shard with small row groups.

After this, shuffling the row-group ORDER at train time is enough -- every
group holds a random mix of classes -- so the loader needs no shuffle buffer.
"""

import argparse
import glob
import os
import random
import shutil
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

BUCKETS = 64
FLUSH_MB = 1500          # in-memory budget across all buckets before flushing
ROW_GROUP = 256          # final row-group size: big enough to be cheap to
                         # read, small enough that one group is ~8 MB


def _flush(buckets, tmp, part_no, schema):
    for b, rows in enumerate(buckets):
        if not rows:
            continue
        tbl = pa.Table.from_pylist(rows, schema=schema)
        pq.write_table(tbl, tmp / f"b{b:03d}_p{part_no:04d}.parquet",
                       compression="zstd")
        rows.clear()


def scatter(src_files, tmp, schema, seed):
    rng = random.Random(seed)
    buckets = [[] for _ in range(BUCKETS)]
    held, part_no, n = 0, 0, 0
    for fi, f in enumerate(src_files):
        pf = pq.ParquetFile(f)
        for g in range(pf.metadata.num_row_groups):
            for row in pf.read_row_group(g).to_pylist():
                buckets[rng.randrange(BUCKETS)].append(row)
                held += len(row["image"]["bytes"])
                n += 1
            if held >= FLUSH_MB * 1024 * 1024:
                _flush(buckets, tmp, part_no, schema)
                part_no += 1
                held = 0
        print(f"  scatter: shard {fi+1}/{len(src_files)}  {n:,} rows",
              flush=True)
    _flush(buckets, tmp, part_no, schema)
    return n


def gather(tmp, out_dir, prefix, schema, seed):
    rng = random.Random(seed + 1)
    total = 0
    for b in range(BUCKETS):
        parts = sorted(tmp.glob(f"b{b:03d}_p*.parquet"))
        if not parts:
            continue
        rows = []
        for p in parts:
            rows.extend(pq.read_table(p).to_pylist())
        rng.shuffle(rows)
        pq.write_table(pa.Table.from_pylist(rows, schema=schema),
                       out_dir / f"{prefix}-{b:05d}-of-{BUCKETS:05d}.parquet",
                       compression="zstd", row_group_size=ROW_GROUP)
        total += len(rows)
        for p in parts:
            p.unlink()
        print(f"  gather: bucket {b+1}/{BUCKETS}  {len(rows):,} rows "
              f"(running {total:,})", flush=True)
    return total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=r"G:\imagenet1k_256\data")
    ap.add_argument("--out", default=r"G:\imagenet1k_256_shuf")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    tmp = out / "_tmp"; tmp.mkdir(exist_ok=True)

    for prefix in ("train", "val"):
        src = sorted(glob.glob(os.path.join(a.src, f"{prefix}-*.parquet")))
        if not src:
            print(f"no {prefix} shards under {a.src}"); continue
        done = sorted(out.glob(f"{prefix}-*-of-*.parquet"))
        if len(done) == BUCKETS:
            print(f"{prefix}: already repacked ({len(done)} shards)"); continue
        schema = pq.ParquetFile(src[0]).schema_arrow
        print(f"\n=== {prefix}: {len(src)} shards -> {BUCKETS} shuffled ===",
              flush=True)
        t0 = time.time()
        n = scatter(src, tmp, schema, a.seed)
        m = gather(tmp, out, prefix, schema, a.seed)
        assert n == m, f"row count changed: {n} in, {m} out"
        print(f"{prefix}: {m:,} rows in {(time.time()-t0)/60:.1f} min",
              flush=True)

    shutil.rmtree(tmp, ignore_errors=True)
    print("\nREPACK COMPLETE ->", out, flush=True)


if __name__ == "__main__":
    main()
