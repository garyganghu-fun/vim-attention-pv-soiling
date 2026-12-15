"""Collect results/*/seed*/metrics.json into one table (mean ± std over seeds).

python summarize.py --results results --out results/summary
-> results/summary.csv (one row per run) and results/summary.md (paper-ready table)
"""
import argparse
import glob
import json
import os

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="results/summary")
    args = ap.parse_args()

    rows = []
    for f in sorted(glob.glob(os.path.join(args.results, "*", "seed*", "metrics.json"))):
        m = json.load(open(f))
        r = {"run": m["run_name"], "seed": m["seed"], "params_M": m["params_M"],
             "best_epoch": m["best_epoch"], "throughput": m.get("throughput_img_s")}
        for s in ("val", "test"):
            if s in m:
                r[f"{s}_acc"] = m[s]["acc"] * 100
                r[f"{s}_f1"] = m[s]["macro_f1"] * 100
        rows.append(r)
    if not rows:
        print("no metrics.json found")
        return
    df = pd.DataFrame(rows)
    df.to_csv(args.out + "_runs.csv", index=False)

    metric_cols = [c for c in ("val_acc", "val_f1", "test_acc", "test_f1") if c in df]
    g = df.groupby("run")
    summ = g[metric_cols].agg(["mean", "std"])
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ["n_seeds"] = g.size()
    summ["params_M"] = g["params_M"].first()
    summ["throughput"] = g["throughput"].mean()
    # rank on validation accuracy: models are selected on validation, never on test
    summ = summ.sort_values("val_acc_mean", ascending=False)
    summ.to_csv(args.out + ".csv")

    lines = ["| Model | " + " | ".join(metric_cols) + " | Params (M) | img/s | seeds |",
             "|---" * (len(metric_cols) + 4) + "|"]
    for run, r in summ.iterrows():
        cells = [f"{r[c + '_mean']:.2f} ± {0 if pd.isna(r[c + '_std']) else r[c + '_std']:.2f}"
                 for c in metric_cols]
        tp = "" if pd.isna(r["throughput"]) else f"{r['throughput']:.0f}"
        lines.append(f"| {run} | " + " | ".join(cells) +
                     f" | {r['params_M']:.2f} | {tp} | {int(r['n_seeds'])} |")
    md = "\n".join(lines)
    open(args.out + ".md", "w").write(md + "\n")
    print(md)


if __name__ == "__main__":
    main()
