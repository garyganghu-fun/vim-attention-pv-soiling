"""Scene-aware train/val/test split: visually similar images (same scene, angle, array) stay together.

1. Embeds every image of an existing split file with DINOv2 (cached to --cache).
2. Clusters images into "scene groups": agglomerative clustering, average linkage, cosine
   similarity >= --threshold between groups. Existing pHash duplicate groups are always kept
   together too.
3. Assigns whole scene groups to train/val/test (70/15/15 per class by default).
4. Reports group sizes and the remaining similarity between test/val and train.

First look at how the threshold behaves (fast, no split written):
    python make_scene_split.py --data-dir $HOME/solar_vim/data2c --split-csv splits/splits_2class.csv --sweep
Then write the split:
    python make_scene_split.py --data-dir $HOME/solar_vim/data2c --split-csv splits/splits_2class.csv \
        --threshold 0.90 --out splits/splits_2class_scene.csv
"""
import argparse
import os
import random
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.cluster import AgglomerativeClustering
from torchvision import transforms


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


def embeddings(paths, args):
    if os.path.exists(args.cache):
        z = np.load(args.cache, allow_pickle=True)
        if list(z["paths"]) == list(paths) and str(z["model"]) == args.model:
            print(f"[scene] using cached embeddings {args.cache}")
            return z["emb"]
    import timm
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    kw = {"img_size": args.img_size} if "dinov2" in args.model else {}
    model = timm.create_model(args.model, pretrained=True, num_classes=0, **kw).eval().to(device)
    cfg = timm.data.resolve_model_data_config(model)
    tf = transforms.Compose([transforms.Resize((args.img_size, args.img_size)), transforms.ToTensor(),
                             transforms.Normalize(cfg["mean"], cfg["std"])])
    out = []
    for i in range(0, len(paths), 64):
        x = torch.stack([tf(Image.open(os.path.join(args.data_dir, p)).convert("RGB"))
                         for p in paths[i:i + 64]]).to(device)
        with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.float16,
                                             enabled=device.type == "cuda"):
            out.append(torch.nn.functional.normalize(model(x).float(), dim=1).cpu().numpy())
        print(f"  embedded {min(i + 64, len(paths))}/{len(paths)}", end="\r")
    print()
    emb = np.concatenate(out)
    os.makedirs(os.path.dirname(os.path.abspath(args.cache)), exist_ok=True)
    np.savez(args.cache, emb=emb, paths=np.array(paths, dtype=object), model=args.model)
    return emb


def scene_groups(emb, phash_group, threshold):
    """cluster id per image, merged with the pHash duplicate groups."""
    n = len(emb)
    lab = AgglomerativeClustering(n_clusters=None, metric="cosine", linkage="average",
                                  distance_threshold=1 - threshold).fit_predict(emb)
    uf = UnionFind(n)
    first = {}
    for i, key in enumerate(zip(["c"] * n, lab)):
        uf.union(first.setdefault(key, i), i)
    for i, g in enumerate(phash_group):
        uf.union(first.setdefault(("p", g), i), i)
    return np.array([uf.find(i) for i in range(n)])


def describe(groups, labels):
    sizes = Counter(groups)
    s = np.array(sorted(sizes.values(), reverse=True))
    mixed = sum(1 for g in sizes if len({l for l, gg in zip(labels, groups) if gg == g}) > 1)
    return {"groups": len(s), "singletons": int((s == 1).sum()), "largest": int(s[0]),
            "top5": s[:5].tolist(), "in_groups_>=10": int(s[s >= 10].sum()), "mixed_label_groups": mixed}


def assign(groups, labels, fr_val, fr_test, seed):
    """whole groups -> splits, filling val/test per class up to their targets (largest groups first)."""
    classes = sorted(set(labels))
    tot = Counter(labels)
    target = {"test": {c: fr_test * tot[c] for c in classes}, "val": {c: fr_val * tot[c] for c in classes}}
    cur = {s: Counter() for s in target}
    members = defaultdict(list)
    for i, g in enumerate(groups):
        members[g].append(i)
    order = list(members)
    random.Random(seed).shuffle(order)
    order.sort(key=lambda g: -len(members[g]))
    split = {}
    for g in order:
        cnt = Counter(labels[i] for i in members[g])
        best, need = "train", 0.0
        for s in ("test", "val"):
            fits = all(cur[s][c] + cnt[c] <= target[s][c] + 2 for c in cnt)
            room = sum(max(0.0, target[s][c] - cur[s][c]) for c in cnt)
            if fits and room > need:
                best, need = s, room
        if best != "train":
            cur[best].update(cnt)
        for i in members[g]:
            split[i] = best
    return [split[i] for i in range(len(groups))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--split-csv", required=True, help="existing split file (paths, labels, pHash groups)")
    ap.add_argument("--out", default="splits/splits_2class_scene.csv")
    ap.add_argument("--threshold", type=float, default=0.90, help="cosine similarity that counts as 'same scene'")
    ap.add_argument("--sweep", action="store_true", help="only report group statistics for several thresholds")
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--test", type=float, default=0.15)
    ap.add_argument("--model", default="vit_small_patch14_dinov2.lvd142m")
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--cache", default="splits/dinov2_embeddings.npz")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    df = pd.read_csv(args.split_csv)
    paths, labels = df.path.tolist(), df.label.tolist()
    ph = df.group.tolist() if "group" in df else list(range(len(df)))
    emb = embeddings(paths, args)

    if args.sweep:
        rows = []
        for t in (0.80, 0.85, 0.88, 0.90, 0.92, 0.95):
            rows.append({"threshold": t, **describe(scene_groups(emb, ph, t), labels)})
        print(pd.DataFrame(rows).to_string(index=False))
        print("\nChoose a threshold where the largest group is still well below the test size "
              f"({int(args.test * len(df))} images) and inspect pairs near it (similarity_check.py figures).")
        return

    groups = scene_groups(emb, ph, args.threshold)
    print(f"[scene] threshold {args.threshold}: {describe(groups, labels)}")
    split = assign(groups, labels, args.val, args.test, args.seed)
    out = pd.DataFrame({"path": paths, "label": labels, "split": split, "group": groups,
                        "phash_group": ph})
    print(out.groupby(["split", "label"]).size().unstack(fill_value=0))

    # remaining similarity between held-out images and train
    E = torch.from_numpy(emb)
    tr = np.where(out.split == "train")[0]
    for s in ("val", "test"):
        idx = np.where(out.split == s)[0]
        if len(idx) == 0:
            print(f"[scene] WARNING: no {s} images - groups too large for this threshold; try a higher one")
            continue
        m = (E[idx] @ E[tr].T).max(1).values.numpy()
        old = None
        if "split" in df:
            otr = np.where(df.split == "train")[0]
            oidx = np.where(df.split == s)[0]
            old = (E[oidx] @ E[otr].T).max(1).values.numpy()
        line = (f"[scene] {s}: max similarity to train  median {np.median(m):.3f}, "
                f">=0.95: {(m >= .95).mean() * 100:.1f}%, >=0.90: {(m >= .90).mean() * 100:.1f}%")
        if old is not None:
            line += (f"   (old split: median {np.median(old):.3f}, >=0.95: {(old >= .95).mean() * 100:.1f}%, "
                     f">=0.90: {(old >= .90).mean() * 100:.1f}%)")
        print(line)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"[scene] wrote {args.out}")


if __name__ == "__main__":
    main()
