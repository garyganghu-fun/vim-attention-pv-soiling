"""Figure 2 of the paper: test accuracy against parameter count (mean +/- s.d. over seeds).

    python plot_acc_params.py --summary results/results_tuned_2class/summary.csv \
        --out figures/acc_vs_params
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mt  # noqa: E402
import pandas as pd  # noqa: E402

# run name -> (label, group, label offset in points)
MODELS = {
    "s12-2-12-2_t":     ("M12-A2-M12-A2 (proposed)", "mamba", (7, -12)),
    "m12-4-12_t":       ("M12-A4-M12", "mamba", (7, 4)),
    "m12-4-12_mlp_t":   ("M12-A4-M12, MLP", "mamba", (7, -4)),
    "vim_tiny_t":       ("Vim-Tiny", "mamba", (-6, -26)),
    "deit_tiny_t":      ("DeiT-Tiny", "main", (6, 6)),
    "resnet18_t":       ("ResNet-18", "main", (7, -4)),
    "mobilenetv3_l_t":  ("MobileNetV3-L", "main", (7, -4)),
    "convnext_femto_t": ("ConvNeXt-Femto", "ref", (-30, 12)),
    "convnext_pico_t":  ("ConvNeXt-Pico", "ref", (7, 4)),
    "convnext_tiny_t":  ("ConvNeXt-Tiny", "ref", (-72, 6)),
}
STYLE = {"mamba": dict(color="#1f5fa8", marker="o", mfc="#1f5fa8"),
         "main": dict(color="#b5532a", marker="s", mfc="#b5532a"),
         "ref": dict(color="#666666", marker="o", mfc="white")}
LEGEND = {"mamba": "Vision Mamba (Vim and hybrids)", "main": "Mainstream CNN / ViT",
          "ref": "ConvNeXt (modern CNN reference)"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", default="results/results_tuned_2class/summary.csv")
    ap.add_argument("--out", default="figures/acc_vs_params")
    args = ap.parse_args()
    s = pd.read_csv(args.summary).set_index("run")
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    seen = set()
    for run, (name, group, off) in MODELS.items():
        if run not in s.index:
            continue
        r, st = s.loc[run], STYLE[group]
        ax.errorbar(r.params_M, r.test_acc_mean, yerr=r.test_acc_std, fmt=st["marker"],
                    color=st["color"], mfc=st["mfc"], ms=7, capsize=3, lw=1,
                    label=None if group in seen else LEGEND[group])
        seen.add(group)
        ax.annotate(name, (r.params_M, r.test_acc_mean), xytext=off, textcoords="offset points",
                    fontsize=8, fontweight="bold" if "proposed" in name else None)
    ax.set_xscale("log")
    ax.set_xticks([4, 6, 8, 12, 20, 30])
    ax.xaxis.set_major_formatter(mt.ScalarFormatter())
    ax.xaxis.set_minor_formatter(mt.NullFormatter())
    ax.set_xlabel("Parameters (millions, log scale)")
    ax.set_ylabel("Test accuracy (%), mean ± s.d. over 5 seeds")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower right", frameon=False)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.savefig(args.out + ".pdf")
    fig.savefig(args.out + ".png", dpi=200)
    print(f"wrote {args.out}.pdf/.png")


if __name__ == "__main__":
    main()
