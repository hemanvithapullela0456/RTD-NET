"""
imagenet_parquet.py  --  parquet-backed ImageNet loader
========================================================
train_progressive.py only knows ImageFolder, and ImageNet arrives as 64
parquet shards. Extracting 1.28 M loose JPEGs would be miserable on Windows
(NTFS directory enumeration, one inode per file, hours of unpacking), so the
parquet stays as-is and this reads it directly.

REQUIRES THE SHUFFLED COPY (repack_imagenet.py). The upstream mirror is
label-sorted -- one class per row group -- so reading it in group order gives
single-class batches. After the repack each 256-row group holds ~250 distinct
classes, which is why this loader needs no shuffle buffer: shuffling the order
of row GROUPS is enough, and it keeps reads sequential-ish inside a shard.

Access pattern: a permutation over row groups, rows emitted within a group,
plus a small per-worker LRU of decoded groups. A DataLoader worker handling
every Nth batch therefore walks a handful of groups at a time and the cache
absorbs it. Only the zstd block is decompressed per miss -- the JPEGs
themselves are decoded lazily, one per sample.
"""

import glob
import io
import os
from collections import OrderedDict

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Sampler


class ParquetImageDataset(Dataset):
    """Map-style dataset over parquet shards holding {image: {bytes}, label}."""

    CACHE = 8          # decoded row groups held per worker

    def __init__(self, files, transform=None):
        self.files = list(files)
        self.transform = transform
        # (file_idx, group_idx, n_rows) for every row group, plus the
        # exclusive-prefix row offsets, so a global index maps to a group by
        # one searchsorted rather than a 1.28 M-entry table.
        groups, offs, total = [], [], 0
        for fi, f in enumerate(self.files):
            md = pq.ParquetFile(f).metadata
            for g in range(md.num_row_groups):
                n = md.row_group(g).num_rows
                groups.append((fi, g, n))
                offs.append(total)
                total += n
        self.groups = groups
        self.offsets = np.asarray(offs, dtype=np.int64)
        self.total = total
        self._pf = {}          # per-worker ParquetFile handles
        self._cache = OrderedDict()

    def __len__(self):
        return self.total

    def _handle(self, fi):
        pf = self._pf.get(fi)
        if pf is None:
            pf = self._pf[fi] = pq.ParquetFile(self.files[fi])
        return pf

    def _read_group(self, fi, g, attempts=6):
        """read_row_group with retries. The shards live on an external drive,
        and one transient 'Error reading bytes from file' killed a 24-hour
        pretrain at epoch 36. Reopen the handle and back off (1, 2, 4, ... s,
        ~1 min in total) before giving up."""
        import time
        for k in range(attempts):
            try:
                return self._handle(fi).read_row_group(g)
            except OSError as e:
                self._pf.pop(fi, None)          # stale handle: reopen
                if k == attempts - 1:
                    raise
                print(f"[imagenet_parquet] read error on {self.files[fi]} "
                      f"group {g} ({e}); retry {k + 1}/{attempts - 1}",
                      flush=True)
                time.sleep(2 ** k)

    def _group(self, gi):
        hit = self._cache.get(gi)
        if hit is not None:
            self._cache.move_to_end(gi)
            return hit
        fi, g, _ = self.groups[gi]
        tbl = self._read_group(fi, g)
        imgs = tbl.column("image").to_pylist()
        labs = tbl.column("label").to_pylist()
        val = (imgs, labs)
        self._cache[gi] = val
        if len(self._cache) > self.CACHE:
            self._cache.popitem(last=False)
        return val

    def __getitem__(self, idx):
        gi = int(np.searchsorted(self.offsets, idx, side="right") - 1)
        imgs, labs = self._group(gi)
        r = idx - int(self.offsets[gi])
        img = Image.open(io.BytesIO(imgs[r]["bytes"]))
        # A handful of ImageNet files are CMYK or greyscale; the model wants 3.
        if img.mode != "RGB":
            img = img.convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, labs[r]


class GroupShuffleSampler(Sampler):
    """Permute row groups, and rows within each -- never across the dataset.

    Random access over 1.28 M rows would decompress a fresh block per sample.
    Because the shards are already globally shuffled on disk, group-level
    permutation gives equivalent mixing at a fraction of the I/O.
    """

    def __init__(self, dataset, seed=0, shuffle=True):
        self.ds, self.seed, self.shuffle = dataset, seed, shuffle
        self.epoch = 0

    def set_epoch(self, e):
        self.epoch = e

    def __len__(self):
        return self.ds.total

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        order = np.arange(len(self.ds.groups))
        if self.shuffle:
            rng.shuffle(order)
        for gi in order:
            start = int(self.ds.offsets[gi])
            n = self.ds.groups[gi][2]
            rows = np.arange(start, start + n)
            if self.shuffle:
                rng.shuffle(rows)
            yield from rows.tolist()


def get_dataloaders_parquet(root, image_size, batch_size, num_workers, seed,
                            collator=None):
    """train/val loaders over a repacked ImageNet directory."""
    tr = sorted(glob.glob(os.path.join(root, "train-*.parquet")))
    va = sorted(glob.glob(os.path.join(root, "val-*.parquet")))
    if not tr:
        raise FileNotFoundError(f"no train-*.parquet under {root}")

    from train_progressive import get_strong_transforms
    train_ds = ParquetImageDataset(tr, get_strong_transforms(image_size, True))
    val_ds = ParquetImageDataset(va, get_strong_transforms(image_size, False))

    sampler = GroupShuffleSampler(train_ds, seed=seed, shuffle=True)
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, sampler=sampler,
        collate_fn=collator, num_workers=num_workers,
        pin_memory=True, drop_last=True,
        persistent_workers=num_workers > 0,
        prefetch_factor=4 if num_workers > 0 else None)
    val_loader = DataLoader(
        val_ds, batch_size=batch_size,
        sampler=GroupShuffleSampler(val_ds, seed=seed, shuffle=False),
        num_workers=num_workers, pin_memory=True,
        persistent_workers=num_workers > 0)
    return train_loader, val_loader, sampler


if __name__ == "__main__":
    import sys
    import time
    root = sys.argv[1] if len(sys.argv) > 1 else r"G:\imagenet1k_256_shuf"
    ds = ParquetImageDataset(sorted(glob.glob(os.path.join(root, "train-*.parquet"))))
    print(f"rows {len(ds):,}  groups {len(ds.groups):,}  shards {len(ds.files)}")

    # 1. round-trip
    img, lab = ds[0]
    print(f"sample 0: {img.size} {img.mode} label={lab}")

    # 2. the property the repack exists to provide: a batch-sized run of
    #    consecutive indices must span many classes, not one.
    labs = [ds[i][1] for i in range(256)]
    print(f"first 256 rows span {len(set(labs))} distinct classes "
          f"(label-sorted input would give 1)")

    # 3. sampler covers every row exactly once
    s = GroupShuffleSampler(ds, seed=0)
    seen = np.fromiter(iter(s), dtype=np.int64)
    print(f"sampler yields {len(seen):,}; unique {len(np.unique(seen)):,}; "
          f"complete={len(np.unique(seen)) == len(ds)}")

    # 4. throughput, cache included
    t0 = time.time()
    for i, idx in enumerate(iter(s)):
        ds[idx]
        if i >= 2000:
            break
    print(f"throughput {2000/(time.time()-t0):.0f} img/s (single process, "
          f"no transform)")
