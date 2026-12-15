"""Statistical comparison of models from their per-image predictions (all seeds).

python stats_compare.py --results results_tuned_2class --ref s12-2-12-2_t --split test
python stats_compare.py --results results_tuned_2class --ref s12-2-12-2_t --split val+test   # pooled

For the reference model vs every other model:
  * mean accuracy difference (over seeds) with a 95% bootstrap CI, resampling TEST IMAGES
    (paired: both models are scored on the same resampled images, averaged over seeds)
  * per-seed exact McNemar tests (seed k of model A vs seed k of model B): how many seeds
    are significant, and the median p-value
  * McNemar on seed-ensembles (majority vote over the seeds of each model)
Also reports "hard" images: misclassified by most runs of all models (label noise / ceiling).
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
from scipy.stats import binomtest


def load(results, split):
    """split: 'val', 'test' or 'val+test' (pooled: both subsets of each seed, concatenated)."""
    parts = split.split("+")
    runs = {}
    for sdir in sorted(glob.glob(os.path.join(results, "*", "seed*", ""))):
        files = [os.path.join(sdir, f"predictions_{p}.csv") for p in parts]
        if not all(os.path.exists(f) for f in files):
            continue
        model = sdir.rstrip(os.sep).split(os.sep)[-2]
        d = pd.concat([pd.read_csv(f).assign(path=lambda x, p=p: p + ":" + x["path"])
                       for f, p in zip(files, parts)])
        d = d.sort_values("path").reset_index(drop=True)
        runs.setdefault(model, []).append(d)
    paths = runs[next(iter(runs))][0]["path"].tolist()
    correct, label = {}, runs[next(iter(runs))][0]["label"].tolist()
    for m, ds in runs.items():
        for d in ds:
            assert d["path"].tolist() == paths, f"{m}: different image list"
        correct[m] = np.stack([(d["label"] == d["pred"]).to_numpy() for d in ds])  # [seeds, N]
        runs[m] = ds
    return paths, label, correct, runs


def mcnemar_exact(a, b):
    """a, b: bool arrays (correct). Exact two-sided McNemar on discordant pairs."""
    n01 = int(np.sum(a & ~b))   # A right, B wrong
    n10 = int(np.sum(~a & b))
    n = n01 + n10
    p = 1.0 if n == 0 else binomtest(n01, n, 0.5).pvalue
    return n01, n10, p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results_tuned_2class")
    ap.add_argument("--ref", required=True)
    ap.add_argument("--split", default="test", help="val, test, or val+test (pooled)")
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    paths, label, C, runs = load(args.results, args.split)
    N = len(paths)
    rng = np.random.default_rng(args.seed)
    idx = rng.integers(0, N, size=(args.boot, N))
    ref = C[args.ref]
    print(f"split={args.split}  images={N}  reference={args.ref} ({ref.shape[0]} seeds)\n")
    rows = []
    for m, cm in C.items():
        if m == args.ref:
            continue
        k = min(len(ref), len(cm))
        a_img, b_img = ref[:k].mean(0), cm[:k].mean(0)       # per-image accuracy over seeds
        diff = (a_img - b_img) * 100
        boot = diff[idx].mean(1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        p_boot = min(1.0, 2 * min((boot <= 0).mean(), (boot >= 0).mean()))
        seed_p = [mcnemar_exact(ref[s], cm[s])[2] for s in range(k)]
        ens_a, ens_b = ref[:k].mean(0) > 0.5, cm[:k].mean(0) > 0.5
        n01, n10, p_ens = mcnemar_exact(ens_a, ens_b)
        rows.append({
            "vs": m, "ref_acc": ref[:k].mean() * 100, "other_acc": cm[:k].mean() * 100,
            "diff": diff.mean(), "ci95": f"[{lo:+.2f}, {hi:+.2f}]", "p_boot": p_boot,
            "seeds_p<.05": f"{sum(p < 0.05 for p in seed_p)}/{k}",
            "median_seed_p": float(np.median(seed_p)),
            "ens_ref_only/other_only": f"{n01}/{n10}", "p_ens_mcnemar": p_ens,
        })
    df = pd.DataFrame(rows).sort_values("diff")
    with pd.option_context("display.width", 200, "display.max_columns", 20,
                           "display.float_format", "{:.3f}".format):
        print(df.to_string(index=False))

    allc = np.concatenate(list(C.values()))                  # [all runs, N]
    frac_wrong = 1 - allc.mean(0)
    hard = np.where(frac_wrong >= 0.8)[0]
    always = np.where(frac_wrong == 1)[0]
    print(f"\nimages wrong in >=80% of all {allc.shape[0]} runs: {len(hard)} ({100*len(hard)/N:.1f}%), "
          f"wrong in every run: {len(always)}")
    print(f"=> accuracy ceiling if those are label noise / ambiguous: ~{100*(1-len(hard)/N):.1f}%")
    out = os.path.join(args.results, f"hard_images_{args.split}.csv")
    pd.DataFrame({"path": [paths[i] for i in hard], "label": [label[i] for i in hard],
                  "frac_runs_wrong": frac_wrong[hard]}).sort_values(
        "frac_runs_wrong", ascending=False).to_csv(out, index=False)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
