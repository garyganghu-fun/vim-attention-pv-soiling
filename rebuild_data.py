"""Recreate the merged image folder used in the paper from the two original Kaggle downloads.

1. Download and unzip both datasets anywhere:
     D1  https://www.kaggle.com/datasets/hemanthsai7/solar-panel-dust-detection
     D2  https://www.kaggle.com/datasets/safwanshamsir99/solar-photovoltaics-panel-for-dust-detection
2. python rebuild_data.py --sources ~/downloads/d1 ~/downloads/d2 --out data/data2c

Every image found under --sources is matched to data/manifest.csv by its MD5 checksum
(exact file match); images that were re-encoded are matched by the nearest perceptual hash
(Hamming distance <= 4) as a fallback. Matched files are copied to <out>/<label>/<name> under the names used in the split
files. A report lists any manifest entries that could not be found.
"""
import argparse
import hashlib
import os
import shutil
from collections import defaultdict

import imagehash
import pandas as pd
from PIL import Image

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", nargs="+", required=True, help="folders with the unzipped downloads")
    ap.add_argument("--manifest", default="data/manifest.csv")
    ap.add_argument("--out", default="data/data2c")
    args = ap.parse_args()

    man = pd.read_csv(args.manifest, dtype=str)
    by_md5 = defaultdict(list)
    for i, r in man.iterrows():
        by_md5[r.md5].append(i)
    found = {}

    files = [os.path.join(d, f) for src in args.sources for d, _, fs in os.walk(src) for f in fs
             if os.path.splitext(f)[1].lower() in IMG_EXT]
    print(f"scanning {len(files)} downloaded images ...")
    unmatched = []
    for f in files:
        md5 = hashlib.md5(open(f, "rb").read()).hexdigest()
        if md5 in by_md5:
            for i in by_md5[md5]:
                found.setdefault(i, f)
        else:
            unmatched.append(f)

    missing = [i for i in man.index if i not in found]
    if missing and unmatched:
        print(f"{len(missing)} entries not matched exactly; trying perceptual hash (distance <= 4) ...")
        cand = []
        for f in unmatched:
            try:
                with Image.open(f) as im:
                    cand.append((imagehash.phash(im.convert("RGB")), f))
            except OSError:
                continue
        for i in missing:
            target = imagehash.hex_to_hash(man.at[i, "phash"])
            best = min(((h - target, f) for h, f in cand), default=None)
            if best is not None and best[0] <= 4:
                found[i] = best[1]

    for i, src in found.items():
        dst = os.path.join(args.out, man.at[i, "path"])
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(src, dst)
    missing = [man.at[i, "path"] for i in man.index if i not in found]
    print(f"copied {len(found)} of {len(man)} images to {args.out}")
    if missing:
        rep = os.path.join(args.out, "missing.txt")
        open(rep, "w").write("\n".join(missing) + "\n")
        print(f"{len(missing)} images not found in the downloads; list in {rep}")


if __name__ == "__main__":
    main()
