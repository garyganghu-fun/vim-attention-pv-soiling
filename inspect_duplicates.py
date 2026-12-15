"""Look at the duplicates found by make_split.py and measure how much they leaked into the
legacy random 80/20 split.

python inspect_duplicates.py --data-dir data/data2c --report splits/splits_2class_duplicates.json

Writes to splits/dup_check/ :
  conflicts_XX.jpg   every duplicate group whose copies have DIFFERENT labels (one row per group)
  groups_XX.jpg      a random sample of ordinary duplicate groups (to check they are real duplicates)
and prints how many validation images of the legacy random split had a copy in its training set.
"""
import argparse
import json
import os
import random

from PIL import Image, ImageDraw


def sheet(groups, data_dir, out_path, thumb=160, max_cols=6):
    rows = len(groups)
    W = thumb * max_cols
    H = (thumb + 18) * rows
    canvas = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(canvas)
    for r, g in enumerate(groups):
        for c, item in enumerate(g[:max_cols]):
            rel = item.split(" (")[0]
            try:
                im = Image.open(os.path.join(data_dir, rel)).convert("RGB")
                im.thumbnail((thumb, thumb))
                canvas.paste(im, (c * thumb, r * (thumb + 18)))
            except Exception:
                pass
            d.text((c * thumb + 2, r * (thumb + 18) + thumb + 2), item[-28:], fill="black")
    canvas.save(out_path, quality=85)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--out", default="splits/dup_check")
    ap.add_argument("--sample", type=int, default=40)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rep = json.load(open(args.report))

    conf = rep["conflicting_label_groups"]
    for i in range(0, len(conf), 10):
        sheet(conf[i:i + 10], args.data_dir, os.path.join(args.out, f"conflicts_{i // 10:02d}.jpg"))
    groups = rep["duplicate_groups"]
    random.Random(0).shuffle(groups)
    sample = groups[:args.sample]
    for i in range(0, len(sample), 10):
        sheet(sample[i:i + 10], args.data_dir, os.path.join(args.out, f"groups_{i // 10:02d}.jpg"))
    print(f"wrote contact sheets for {len(conf)} conflicting and {len(sample)} sampled groups to {args.out}/")

    # ---- near-duplicates across the legacy random split (ImageFolder order, stratified 80/20, random_state=42)
    from sklearn.model_selection import train_test_split
    from torchvision import datasets
    ds = datasets.ImageFolder(args.data_dir)
    rel = [os.path.relpath(p, args.data_dir) for p, _ in ds.imgs]
    tr, va = train_test_split(list(range(len(rel))), test_size=0.2, stratify=ds.targets, random_state=42)
    group_of = {}
    for gi, g in enumerate(rep["duplicate_groups"]):
        for item in g:
            group_of[item.split(" (")[0]] = gi
    train_groups = {group_of[rel[i]] for i in tr if rel[i] in group_of}
    leaked = [i for i in va if rel[i] in group_of and group_of[rel[i]] in train_groups]
    print(f"legacy random 80/20 split: {len(leaked)} of {len(va)} validation images "
          f"({100 * len(leaked) / len(va):.1f}%) have a near-duplicate in the training set")


if __name__ == "__main__":
    main()
