"""Does scene similarity between training and test images inflate accuracy?

For every val/test image: find its most similar TRAINING image using DINOv2 embeddings
(cosine similarity), then compare the trained models' accuracy across similarity bands.
No retraining: uses the predictions_<split>.csv files of runs you already have.

python similarity_check.py --data-dir $HOME/solar_vim/data2c --split-csv splits/splits_2class.csv \
       --results results_tuned_2class --split test --out figures/similarity

Prints and writes (in --out):
  * accuracy per similarity quartile (Q1 = least similar to any training image, Q4 = most),
    per model (mean over seeds) and for all runs together, with Q4-Q1 and a bootstrap CI
  * Spearman correlation between an image's max similarity and how often it is classified right
  * 1-NN accuracy: label of the most similar training image used as the prediction
    (if this alone is close to the models' accuracy, "find the same scene" explains a lot)
  * accuracy when the nearest training image has the SAME vs a DIFFERENT label
  * per_image_<split>.csv, sim_bands_<split>.png, pairs_Q*_<split>.png (test image | nearest train image)
"""
import argparse
import glob
import os
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from torchvision import transforms  # noqa: E402


def embed(paths, data_dir, model, tf, device, bs=64):
    out = []
    for i in range(0, len(paths), bs):
        x = torch.stack([tf(Image.open(os.path.join(data_dir, p)).convert("RGB"))
                         for p in paths[i:i + bs]]).to(device)
        with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.float16,
                                             enabled=device.type == "cuda"):
            f = model(x).float()
        out.append(torch.nn.functional.normalize(f, dim=1).cpu())
        print(f"  embedded {min(i + bs, len(paths))}/{len(paths)}", end="\r")
    print()
    return torch.cat(out)


def load_correct(results, split, paths):
    """model -> [seeds, N] bool, aligned to `paths`."""
    pos = {p: i for i, p in enumerate(paths)}
    C = {}
    for f in sorted(glob.glob(os.path.join(results, "*", "seed*", f"predictions_{split}.csv"))):
        model = f.split(os.sep)[-3]
        d = pd.read_csv(f)
        c = np.full(len(paths), np.nan)
        for p, l, pr in zip(d["path"], d["label"], d["pred"]):
            if p in pos:
                c[pos[p]] = float(l == pr)
        C.setdefault(model, []).append(c)
    return {m: np.stack(v) for m, v in C.items()}


def boot_diff(a, b, rng, n=10000):
    """95% CI of mean(a) - mean(b), resampling images within each group."""
    da = a[rng.integers(0, len(a), (n, len(a)))].mean(1)
    db = b[rng.integers(0, len(b), (n, len(b)))].mean(1)
    d = (da - db) * 100
    return np.percentile(d, [2.5, 97.5]), min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))


def pair_sheet(rows, data_dir, out, title):
    if not rows:
        return
    fig, axes = plt.subplots(len(rows), 2, figsize=(5.2, 2.5 * len(rows)), squeeze=False)
    for i, r in enumerate(rows):
        for j, (p, lab) in enumerate([(r["path"], r["label"]), (r["nn_path"], r["nn_label"])]):
            ax = axes[i][j]
            ax.imshow(Image.open(os.path.join(data_dir, p)).convert("RGB").resize((224, 224)))
            ax.set_xticks([])
            ax.set_yticks([])
            head = (f"{'test' if j == 0 else 'nearest train'}: {lab}\n"
                    + (f"sim {r['max_sim']:.3f}  acc {r['acc_all'] * 100:.0f}%" if j == 0 else os.path.basename(p)[:26]))
            ax.set_title(head, fontsize=8)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--split-csv", required=True)
    ap.add_argument("--results", required=True, help="folder with <run>/seed*/predictions_<split>.csv")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--model", default="vit_small_patch14_dinov2.lvd142m")
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--examples", type=int, default=5, help="pairs per quartile sheet")
    ap.add_argument("--out", default="figures/similarity")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(args.seed)

    import timm
    model = timm.create_model(args.model, pretrained=True, num_classes=0, img_size=args.img_size)
    model.eval().to(device)
    cfg = timm.data.resolve_model_data_config(model)
    tf = transforms.Compose([transforms.Resize((args.img_size, args.img_size)), transforms.ToTensor(),
                             transforms.Normalize(cfg["mean"], cfg["std"])])

    df = pd.read_csv(args.split_csv)
    tr = df[df.split == "train"].reset_index(drop=True)
    ev = df[df.split == args.split].reset_index(drop=True)
    print(f"[sim] {args.model}: embedding {len(tr)} train + {len(ev)} {args.split} images")
    Etr = embed(tr.path.tolist(), args.data_dir, model, tf, device)
    Eev = embed(ev.path.tolist(), args.data_dir, model, tf, device)
    S = Eev @ Etr.T                                     # cosine similarities [N_eval, N_train]
    top = S.topk(5, dim=1)
    nn_idx = top.indices[:, 0].numpy()
    ev["max_sim"] = top.values[:, 0].numpy()
    ev["nn_path"] = tr.path.to_numpy()[nn_idx]
    ev["nn_label"] = tr.label.to_numpy()[nn_idx]
    ev["nn_same_label"] = ev.nn_label == ev.label
    k5 = tr.label.to_numpy()[top.indices.numpy()]       # [N, 5]
    ev["knn5_pred"] = [pd.Series(r).mode().iloc[0] for r in k5]

    C = load_correct(args.results, args.split, ev.path.tolist())
    if not C:
        raise SystemExit(f"no predictions_{args.split}.csv under {args.results}")
    allc = np.concatenate(list(C.values()))             # [runs, N]
    ev["acc_all"] = np.nanmean(allc, 0)
    for m, c in C.items():
        ev[f"acc_{m}"] = np.nanmean(c, 0)

    ev["band"] = pd.qcut(ev.max_sim.rank(method="first"), 4, labels=["Q1 least similar", "Q2", "Q3", "Q4 most similar"])
    edges = ev.groupby("band", observed=True).max_sim.agg(["min", "max", "size"])

    print(f"\n=== {args.split}: {len(ev)} images, {len(C)} models, {allc.shape[0]} runs ===")
    print("\nmax similarity to any training image (cosine):")
    print(ev.max_sim.describe(percentiles=[.1, .25, .5, .75, .9]).round(3).to_string())
    print("\nsimilarity quartiles:")
    print(edges.round(3).to_string())

    rows = []
    for m in list(C) + ["acc_all"]:
        col = m if m == "acc_all" else f"acc_{m}"
        g = ev.groupby("band", observed=True)[col].mean() * 100
        q1 = ev.loc[ev.band == "Q1 least similar", col].to_numpy()
        q4 = ev.loc[ev.band == "Q4 most similar", col].to_numpy()
        ci, p = boot_diff(q4, q1, rng)
        rows.append({"model": "ALL RUNS" if m == "acc_all" else m, **{b: g[b] for b in g.index},
                     "Q4-Q1": g.iloc[-1] - g.iloc[0], "CI95": f"[{ci[0]:+.1f}, {ci[1]:+.1f}]", "p": p})
    tab = pd.DataFrame(rows)
    with pd.option_context("display.width", 220, "display.max_columns", 20, "display.float_format", "{:.2f}".format):
        print("\naccuracy (%) by similarity quartile, mean over seeds:")
        print(tab.to_string(index=False))
    tab.to_csv(os.path.join(args.out, f"acc_by_band_{args.split}.csv"), index=False)

    rho, p_rho = spearmanr(ev.max_sim, ev.acc_all)
    print(f"\nSpearman(max similarity, per-image accuracy over all runs) = {rho:+.3f}  (p = {p_rho:.2g})")
    knn1 = (ev.nn_label == ev.label).mean() * 100
    knn5 = (ev.knn5_pred == ev.label).mean() * 100
    print(f"1-NN accuracy (label of most similar training image): {knn1:.1f}%   5-NN: {knn5:.1f}%   "
          f"models (all runs): {ev.acc_all.mean() * 100:.1f}%")
    same = ev[ev.nn_same_label].acc_all.to_numpy()
    diff = ev[~ev.nn_same_label].acc_all.to_numpy()
    ci, p = boot_diff(same, diff, rng)
    print(f"model accuracy when nearest training image has the SAME label: {same.mean() * 100:.1f}% "
          f"(n={len(same)}), a DIFFERENT label: {diff.mean() * 100:.1f}% (n={len(diff)}); "
          f"difference {100 * (same.mean() - diff.mean()):+.1f} {ci.round(1).tolist()}, p={p:.3g}")

    # within the most-similar quartile, what fraction have a near-identical neighbour?
    for thr in (0.95, 0.90, 0.85, 0.80):
        print(f"  {args.split} images with a training neighbour of similarity >= {thr}: "
              f"{(ev.max_sim >= thr).mean() * 100:.1f}%")

    ev.drop(columns=["knn5_pred"]).to_csv(os.path.join(args.out, f"per_image_{args.split}.csv"), index=False)

    # plot: accuracy per quartile, all runs, with per-image bootstrap error bars
    fig, ax = plt.subplots(figsize=(6, 3.6))
    means, los, his = [], [], []
    for b in ev.band.cat.categories:
        v = ev.loc[ev.band == b, "acc_all"].to_numpy()
        bs = v[rng.integers(0, len(v), (5000, len(v)))].mean(1) * 100
        means.append(v.mean() * 100)
        los.append(np.percentile(bs, 2.5))
        his.append(np.percentile(bs, 97.5))
    xs = np.arange(4)
    ax.errorbar(xs, means, yerr=[np.array(means) - los, np.array(his) - means], fmt="o", capsize=4, color="0.3")
    ax.set_xticks(xs, [f"{b}\n{lo:.2f}-{hi:.2f}" for b, lo, hi in zip(ev.band.cat.categories, edges["min"], edges["max"])], fontsize=7)
    ax.set_ylabel("accuracy, all runs (%)")
    ax.set_title(f"{args.split}: accuracy vs similarity to nearest training image", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, f"sim_bands_{args.split}.png"), dpi=150)
    plt.close(fig)

    # example pairs per quartile + the most similar pairs overall
    rnd = random.Random(args.seed)
    for b in ev.band.cat.categories:
        sub = ev[ev.band == b].to_dict("records")
        pair_sheet(rnd.sample(sub, min(args.examples, len(sub))), args.data_dir,
                   os.path.join(args.out, f"pairs_{str(b).split()[0]}_{args.split}.png"), f"{b}: random examples")
    pair_sheet(ev.sort_values("max_sim", ascending=False).head(args.examples).to_dict("records"),
               args.data_dir, os.path.join(args.out, f"pairs_top_{args.split}.png"), "most similar pairs")
    print(f"\nwrote figures and per-image table to {args.out}/")


if __name__ == "__main__":
    main()
