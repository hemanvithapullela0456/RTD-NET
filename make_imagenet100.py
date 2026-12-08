"""
make_imagenet100.py  --  100-class ImageNet subset for architecture screening
=============================================================================
Why: on AID / NWPU a real architectural effect is smaller than the +/-0.18
seed noise, which is how eight mechanisms all read as null. Pretraining
quality is what moved accuracy, so candidate blocks are screened by how well
the network learns ImageNet, where differences of a few points are
unambiguous. The full 1000-class pretrain takes ~44 min/epoch; this subset
takes about a tenth of that.

Classes: every tenth ImageNet label (0, 10, ..., 990), relabelled 0..99.
That spreads the subset across the whole label hierarchy instead of taking
one contiguous (and therefore semantically clustered) block. It is NOT the
CMC "ImageNet-100" class list, so numbers are only comparable within this
study.

The source shards are already globally shuffled (repack_imagenet.py), so
filtered rows stay shuffled and are written out in order, in 256-row groups,
which is exactly the layout imagenet_parquet.py expects. Output is a few GB.

    python make_imagenet100.py [src] [dst]
"""

import glob
import os
import sys
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

SRC = r"C:\data\imagenet1k_256_shuf"
DST = r"C:\data\imagenet100_shuf"
STEP = 10                # keep labels 0, 10, ..., 990
ROWS_PER_SHARD = 16384
GROUP = 256


def convert(split, src, dst):
    files = sorted(glob.glob(os.path.join(src, f"{split}-*.parquet")))
    if len(files) != 64:
        raise SystemExit(f"expected 64 {split} shards in {src}, found {len(files)}")
    writer, shard, in_shard, total = None, 0, 0, 0
    tmp_paths = []

    def open_next():
        nonlocal writer, shard, in_shard
        if writer is not None:
            writer.close()
        p = os.path.join(dst, f"{split}-{shard:05d}.parquet.tmp")
        tmp_paths.append(p)
        writer = pq.ParquetWriter(p, schema, compression="zstd")
        shard += 1
        in_shard = 0

    schema = None
    t0 = time.time()
    for i, f in enumerate(files):
        tbl = pq.read_table(f)
        # numpy, not pyarrow.compute: this env's pyarrow has no remainder()
        labels = tbl["label"].to_numpy()
        keep = labels % STEP == 0
        sub = tbl.filter(pa.array(keep))
        sub = sub.set_column(sub.schema.get_field_index("label"),
                             sub.schema.field("label"),
                             pa.array(labels[keep] // STEP, type=pa.int64()))
        if schema is None:
            schema = sub.schema
            open_next()
        off = 0
        while off < sub.num_rows:
            if in_shard >= ROWS_PER_SHARD:
                open_next()
            n = min(sub.num_rows - off, ROWS_PER_SHARD - in_shard)
            writer.write_table(sub.slice(off, n), row_group_size=GROUP)
            off += n
            in_shard += n
        total += sub.num_rows
        print(f"  {split} {i + 1}/64  kept {total:,}  "
              f"[{time.time() - t0:.0f}s]", flush=True)
    writer.close()
    # Final names carry the shard count, like the source; written as .tmp
    # first so a half-built directory is never mistaken for a finished one.
    n = len(tmp_paths)
    for k, p in enumerate(tmp_paths):
        os.replace(p, os.path.join(dst, f"{split}-{k:05d}-of-{n:05d}.parquet"))
    return total


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else SRC
    dst = sys.argv[2] if len(sys.argv) > 2 else DST
    os.makedirs(dst, exist_ok=True)
    # val first: small, and it doubles as a quick check of the filter
    nv = convert("val", src, dst)
    nt = convert("train", src, dst)
    labs = np.concatenate([pq.read_table(f, columns=["label"])["label"].to_numpy()
                           for f in sorted(glob.glob(os.path.join(dst, "val-*.parquet")))])
    print(f"done: train {nt:,}  val {nv:,}  val labels "
          f"{labs.min()}..{labs.max()}, {len(np.unique(labs))} distinct")


if __name__ == "__main__":
    main()
