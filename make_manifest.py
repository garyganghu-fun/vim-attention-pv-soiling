"""Write data/manifest.csv: one row per image of the merged dataset used in the paper.

Columns: path (relative to the data folder, as in the split files), label, source (D1/D2),
bytes, md5, phash (16 hex digits). rebuild_data.py uses this file to recreate the merged
folder from the two original Kaggle downloads, so the images themselves need not be shared.

    python make_manifest.py --data-dir data/data2c --out data/manifest.csv
"""
import argparse
import hashlib
import os

import imagehash
import pandas as pd
from PIL import Image

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def source_of(name):
    # D1 (Kaggle "Solar Panel Dust Detection") files contain "Imgclean" / "Imgdirty";
    # every other file comes from D2 (SolNet).
    return "D1" if ("Imgclean" in name or "Imgdirty" in name) else "D2"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out", default="data/manifest.csv")
    args = ap.parse_args()
    rows = []
    for label in sorted(os.listdir(args.data_dir)):
        cdir = os.path.join(args.data_dir, label)
        if not os.path.isdir(cdir):
            continue
        for name in sorted(os.listdir(cdir)):
            if os.path.splitext(name)[1].lower() not in IMG_EXT:
                continue
            f = os.path.join(cdir, name)
            data = open(f, "rb").read()
            with Image.open(f) as im:
                ph = str(imagehash.phash(im.convert("RGB")))
            rows.append({"path": f"{label}/{name}", "label": label, "source": source_of(name),
                         "bytes": len(data), "md5": hashlib.md5(data).hexdigest(), "phash": ph})
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    df.to_csv(args.out, index=False)
    print(df.groupby(["label", "source"]).size().to_string())
    print(f"wrote {args.out}: {len(df)} images")


if __name__ == "__main__":
    main()
