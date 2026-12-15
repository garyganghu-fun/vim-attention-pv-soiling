"""Create a fixed, duplicate-aware train/val/test split.

Expects   DATA_DIR/<class_name>/<images>   (here data/data2c/clean, data/data2c/dusty).

1. Computes a perceptual hash (pHash) of every image.
2. Groups images whose hashes differ by <= --max-dist bits (near-duplicates, e.g. the same
   photo re-uploaded in both Kaggle datasets, resized or re-compressed).
3. Assigns whole groups to train/val/test, stratified by class, so a duplicate can never
   sit in both training and evaluation data.
4. Reports duplicate groups and groups whose copies carry *different* labels.

Usage:
    python make_split.py --data-dir data/data2c --out splits/splits_2class.csv
"""
import argparse
import json
import os
import random
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from PIL import Image

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def phash_bits(path):
    import imagehash
    with Image.open(path) as im:
        return imagehash.phash(im.convert("RGB")).hash.flatten()  # 64 bools


class UnionFind:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, a):
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out", default="splits/splits.csv")
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--test", type=float, default=0.15)
    ap.add_argument("--max-dist", type=int, default=4,
                    help="max Hamming distance between pHashes to count as duplicates (0 = identical hash)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--conflicts", choices=["drop", "keep"], default="drop",
                    help="what to do with duplicate groups whose copies have different labels")
    args = ap.parse_args()

    rows = []
    for cls in sorted(os.listdir(args.data_dir)):
        cdir = os.path.join(args.data_dir, cls)
        if not os.path.isdir(cdir):
            continue
        for root, _, files in os.walk(cdir):
            for f in sorted(files):
                if os.path.splitext(f)[1].lower() in IMG_EXT:
                    rows.append((os.path.relpath(os.path.join(root, f), args.data_dir), cls))
    print(f"found {len(rows)} images in classes {Counter(c for _, c in rows)}")

    hashes, ok_rows = [], []
    for rel, cls in rows:
        try:
            hashes.append(phash_bits(os.path.join(args.data_dir, rel)))
            ok_rows.append((rel, cls))
        except Exception as e:  # unreadable/corrupt file
            print(f"  skipping unreadable {rel}: {e}")
    rows = ok_rows
    H = np.packbits(np.array(hashes, dtype=np.uint8), axis=1)  # [N, 8] bytes
    n = len(rows)

    # pairwise Hamming distances, chunked
    uf = UnionFind(n)
    popcount = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    for i in range(0, n, 512):
        x = H[i:i + 512]
        d = popcount[np.bitwise_xor(x[:, None, :], H[None, :, :])].sum(-1)  # [b, N]
        for a, b in zip(*np.where(d <= args.max_dist)):
            a += i
            if a < b:
                uf.union(a, b)

    groups = defaultdict(list)
    for i in range(n):
        groups[uf.find(i)].append(i)
    dup_groups = [g for g in groups.values() if len(g) > 1]
    conflict_groups = [g for g in dup_groups if len({rows[i][1] for i in g}) > 1]
    n_dup_imgs = sum(len(g) - 1 for g in dup_groups)
    print(f"duplicate groups: {len(dup_groups)}  (extra copies: {n_dup_imgs})")
    print(f"groups with conflicting labels: {len(conflict_groups)}")

    # assign groups to splits, stratified by (majority) label
    rng = random.Random(args.seed)
    by_label = defaultdict(list)
    for root, members in groups.items():
        labels = Counter(rows[i][1] for i in members)
        if len(labels) > 1 and args.conflicts == "drop":
            continue
        by_label[labels.most_common(1)[0][0]].append(members)
    split_of = {}
    for label, glist in by_label.items():
        rng.shuffle(glist)
        total = sum(len(g) for g in glist)
        targets = {"test": args.test * total, "val": args.val * total}
        filled = {"test": 0, "val": 0}
        for g in glist:
            for s in ("test", "val"):
                if filled[s] + len(g) <= targets[s] + 0.5:
                    filled[s] += len(g)
                    split = s
                    break
            else:
                split = "train"
            for i in g:
                split_of[i] = split

    out = pd.DataFrame([
        {"path": rows[i][0], "label": rows[i][1], "split": split_of[i], "group": uf.find(i)}
        for i in range(n) if i in split_of])
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    out.to_csv(args.out, index=False)
    print(out.groupby(["split", "label"]).size().unstack(fill_value=0))

    report = {
        "n_images": n, "max_dist": args.max_dist,
        "duplicate_groups": [[rows[i][0] for i in g] for g in dup_groups],
        "conflicting_label_groups": [[f"{rows[i][0]} ({rows[i][1]})" for i in g]
                                     for g in conflict_groups],
        "conflicts_policy": args.conflicts,
    }
    rep_path = os.path.splitext(args.out)[0] + "_duplicates.json"
    with open(rep_path, "w") as f:
        json.dump(report, f, indent=1)
    print(f"wrote {args.out} and {rep_path}")


if __name__ == "__main__":
    main()
