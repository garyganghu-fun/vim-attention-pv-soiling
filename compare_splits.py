"""Like-for-like comparison of two splits on the SAME held-out images.

Images that are held out (val or test) in BOTH splits are scored by models trained on split A
and by models trained on split B. Differences then come from the training sets only.

python compare_splits.py --split-a splits/splits_2class.csv --results-a results_tuned_2class \
    --split-b splits/splits_2class_scene.csv --results-b results_scene_2class \
    --emb splits/dinov2_embeddings.npz
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd


def per_image_acc(results, paths):
    """model -> per-image accuracy (mean over seeds) on val+test predictions."""
    pos = {p: i for i, p in enumerate(paths)}
    acc = {}
    for mdir in sorted(glob.glob(os.path.join(results, "*", ""))):
        m = os.path.basename(os.path.dirname(mdir))
        seeds = []
        for sdir in sorted(glob.glob(os.path.join(mdir, "seed*"))):
            c = np.full(len(paths), np.nan)
            for f in ("predictions_val.csv", "predictions_test.csv"):
                fp = os.path.join(sdir, f)
                if os.path.exists(fp):
                    d = pd.read_csv(fp)
                    for p, l, pr in zip(d.path, d.label, d.pred):
                        if p in pos:
                            c[pos[p]] = float(l == pr)
            seeds.append(c)
        if seeds:
            acc[m] = np.nanmean(np.stack(seeds), 0)
    return acc


def boot(d, rng, n=20000):
    b = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return np.percentile(b, [2.5, 97.5]), min(1.0, 2 * min((b <= 0).mean(), (b >= 0).mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-a", required=True)
    ap.add_argument("--results-a", required=True)
    ap.add_argument("--split-b", required=True)
    ap.add_argument("--results-b", required=True)
    ap.add_argument("--emb", required=True)
    ap.add_argument("--near", type=float, default=0.95)
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    A = pd.read_csv(args.split_a).set_index("path")
    B = pd.read_csv(args.split_b).set_index("path")
    z = np.load(args.emb, allow_pickle=True)
    paths = list(z["paths"])
    E = z["emb"].astype(np.float32)
    idx = {p: i for i, p in enumerate(paths)}
    held = lambda S: set(S.index[S.split.isin(["val", "test"])])
    common = sorted(held(A) & held(B) & set(paths))
    print(f"held out in A: {len(held(A))}, in B: {len(held(B))}, in BOTH: {len(common)}")

    def maxsim(S, imgs):
        tr = [idx[p] for p in S.index[S.split == "train"] if p in idx]
        return (E[[idx[p] for p in imgs]] @ E[tr].T).max(1)

    simA, simB = maxsim(A, common), maxsim(B, common)
    print(f"on common images: max sim to train A median {np.median(simA):.3f} (>= {args.near}: "
          f"{(simA >= args.near).mean() * 100:.1f}%), B median {np.median(simB):.3f} "
          f"(>= {args.near}: {(simB >= args.near).mean() * 100:.1f}%)")
    accA, accB = per_image_acc(args.results_a, common), per_image_acc(args.results_b, common)
    models = [m for m in accA if m in accB]
    near = simA >= args.near
    rows = []
    for m in models + ["ALL"]:
        a = np.nanmean([accA[k] for k in models], 0) if m == "ALL" else accA[m]
        b = np.nanmean([accB[k] for k in models], 0) if m == "ALL" else accB[m]
        r = {"model": m, "n": len(common), "acc_A": a.mean() * 100, "acc_B": b.mean() * 100}
        d = (a - b) * 100
        ci, p = boot(d, rng)
        r.update({"A-B": d.mean(), "CI": f"[{ci[0]:+.1f},{ci[1]:+.1f}]", "p": p})
        for name, mask in (("near", near), ("far", ~near)):
            dd = d[mask]
            ci2, p2 = boot(dd, rng)
            r.update({f"A-B {name} (n={mask.sum()})": dd.mean(), f"CI {name}": f"[{ci2[0]:+.1f},{ci2[1]:+.1f}]",
                      f"p {name}": p2})
        rows.append(r)
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.float_format", "{:.2f}".format):
        print(pd.DataFrame(rows).to_string(index=False))
    print(f"\n'near' = common images whose nearest training image in split A has similarity >= {args.near} "
          f"(a near-identical scene in A's training set, absent from B's).")


if __name__ == "__main__":
    main()
