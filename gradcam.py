"""Grad-CAM for the trained models (Vim, hybrids, DeiT/ViT and CNNs), side by side.

Example (run from ~/solar_vim, after training):
    python gradcam.py --data-dir $HOME/solar_vim/data2c \
        --models vim_tiny=results_final_2class/vim_tiny/seed0 \
                 mid_12-4-12=results_final_2class/mid_12-4-12/seed0 \
                 deit_tiny=results_final_2class/deit_tiny/seed0 \
                 convnext_tiny=results_final_2class/convnext_tiny/seed0 \
        --split test --n-per-group 4 --out figures/gradcam

Each --models entry is  label=<run folder containing best.ckpt and metrics.json>[@layer].
The optional @layer overrides --hybrid-layer for that one entry, so the same hybrid run can
appear twice, e.g.  hybrid=runs/s12/seed0  hybrid_mid=runs/s12/seed0@attn_stage1

Paper figure (one compact grid, model names only as column headers):
    python gradcam.py ... --images clean/a.jpg clean/b.jpg dusty/c.jpg ... --compact \
        --rows-per-figure 6 --out figures/gradcam_paper

Images: by default picks --n-per-group images from each of these groups, using the FIRST
model's predictions_<split>.csv: correctly classified images of every class, and
misclassified images. Or pass --images clean/a.jpg dusty/b.jpg ... (paths relative to --data-dir).

Which features are explained:
  * Vim / hybrids : token features after the final norm (default), or the output of an
                    attention stage with  --hybrid-layer attn_stage1  (stage index in the schedule)
  * DeiT / ViT    : patch tokens from forward_features (prefix/cls tokens removed)
  * CNNs          : last feature map from forward_features
The CAM explains the PREDICTED class (use --target label to explain the true class).

Outputs (in --out):
  gradcam_<k>.png   grids: rows = images, columns = original + one column per model
  gradcam_images.csv  the images used, with each model's prediction and probability
"""
import argparse
import json
import math
import os
import random
from argparse import Namespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402
from torchvision import transforms  # noqa: E402

from src.data import MEAN, STD  # noqa: E402
from src.models import HybridVim, OfficialVim, TimmModel, build_model  # noqa: E402


# ------------------------------------------------------------------ model loading
def load_run(run_dir, device):
    ckpt = torch.load(os.path.join(run_dir, "best.ckpt"), map_location="cpu", weights_only=False)
    hp = Namespace(**ckpt["hyper_parameters"])
    classes = json.load(open(os.path.join(run_dir, "metrics.json")))["classes"]
    model = build_model(hp, num_classes=len(classes))
    state = {k[4:]: v for k, v in ckpt["state_dict"].items() if k.startswith("net.")}
    model.load_state_dict(state)
    if isinstance(model, OfficialVim):
        # Same computation as the official forward (verified by check_setup.py), but with
        # access to the token features: 24 Mamba layers, cls in the middle, cls pooling.
        hyb = HybridVim(model.vim, schedule="M24", cls_pos="middle", pool="cls",
                        num_classes=len(classes))
        hyb.classifier.load_state_dict(model.classifier.state_dict())
        model = hyb
    return model.eval().to(device), classes


# ------------------------------------------------------------------ Grad-CAM
def tokens_to_grid(t):
    n = t.shape[0]
    s = int(math.isqrt(n))
    assert s * s == n, f"{n} tokens is not a square grid"
    return t.reshape(s, s)


def gradcam(model, x, target, hybrid_layer="auto"):
    """x: [1,3,H,W]. Returns (cam [h,w] in 0..1, probs [C]).

    Class-token models (Vim, DeiT/ViT) read only the class token at the last layer, so
    patch tokens there get zero gradient. 'auto' therefore takes the features entering the
    last token-mixing layer: the residual stream before Vim's last Mamba mixer, or the
    input of a ViT's last attention block. Mean-pooled hybrids use their final features."""
    model.zero_grad(set_to_none=True)
    if isinstance(model, HybridVim):
        model.capture = []
        logits = model(x)
        feats = dict(model.capture)
        model.capture = None
        layer = hybrid_layer
        if layer == "auto":
            if model.pool == "cls":
                layer = [k for k in feats if k.startswith("mamba_stage")][-1]
            else:
                layer = "final"
        if layer not in feats:
            raise SystemExit(f"--hybrid-layer {layer} not available; options: {list(feats)}")
        A = feats[layer]
        A.retain_grad()
        mode, drop = "tokens", [model.cls_index]
    else:
        net = model.net
        store = {}
        handle = None
        if hasattr(net, "blocks") and getattr(net, "global_pool", None) == "token":
            def hook(_m, _i, out):
                out.retain_grad()
                store["A"] = out
            handle = net.blocks[-1].norm1.register_forward_hook(hook)
            logits = net(x)
            handle.remove()
            A = store["A"]
        else:
            A = net.forward_features(x)
            A.retain_grad()
            logits = net.forward_head(A)
        mode = "tokens" if A.dim() == 3 else "map"
        drop = list(range(getattr(net, "num_prefix_tokens", 1))) if mode == "tokens" else []
    probs = logits.float().softmax(1)[0].detach().cpu()
    t = int(probs.argmax()) if target is None else target
    logits[0, t].backward()
    a, g = A[0].detach().float(), A.grad[0].float()
    if mode == "tokens":                       # [N, D]
        keep = [i for i in range(a.shape[0]) if i not in drop]
        a, g = a[keep], g[keep]
        w = g.mean(0)                          # channel weights
        cam = tokens_to_grid(F.relu(a @ w))
    else:                                      # [C, H, W]
        w = g.mean((1, 2))
        cam = F.relu((w[:, None, None] * a).sum(0))
    if float(cam.max()) <= 0:
        print("[gradcam] WARNING: empty map (no positive evidence at this layer) - report this")
    cam = cam - cam.min()
    cam = cam / (cam.max() + 1e-8)
    return cam.cpu(), probs


def overlay(img, cam, alpha=0.45):
    cam = F.interpolate(cam[None, None], size=img.shape[:2], mode="bilinear",
                        align_corners=False)[0, 0].numpy()
    heat = plt.get_cmap("jet")(cam)[..., :3]
    return np.clip((1 - alpha) * img + alpha * heat, 0, 1)


# ------------------------------------------------------------------ image selection
def pick_images(first_run, split, n, seed):
    p = pd.read_csv(os.path.join(first_run, f"predictions_{split}.csv"))
    rng = random.Random(seed)
    chosen = []
    for c in sorted(p["label"].unique()):
        ok = p[(p.label == c) & (p.pred == c)]["path"].tolist()
        chosen += rng.sample(ok, min(n, len(ok)))
    wrong = p[p.label != p.pred]["path"].tolist()
    chosen += rng.sample(wrong, min(n, len(wrong)))
    return chosen, dict(zip(p["path"], p["label"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--models", nargs="+", required=True, help="label=run_dir ...")
    ap.add_argument("--images", nargs="*", default=None)
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--n-per-group", type=int, default=4)
    ap.add_argument("--target", default="pred", choices=["pred", "label"])
    ap.add_argument("--hybrid-layer", default="auto", help="auto, final, attn_stage<i> or mamba_stage<i>")
    ap.add_argument("--rows-per-figure", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="figures/gradcam")
    ap.add_argument("--compact", action="store_true",
                    help="paper layout: column headers once, prediction printed in each panel")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    runs, layer_of = [], {}
    for m in args.models:
        label, spec = m.split("=", 1)
        run_dir, _, layer = spec.partition("@")
        runs.append((label, run_dir))
        layer_of[label] = layer or args.hybrid_layer
    if args.images:
        paths, label_of = args.images, {}
        for r in runs:
            f = os.path.join(r[1], f"predictions_{args.split}.csv")
            if os.path.exists(f):
                d = pd.read_csv(f)
                label_of = dict(zip(d["path"], d["label"]))
                break
    else:
        paths, label_of = pick_images(runs[0][1], args.split, args.n_per_group, args.seed)

    tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor()])
    norm = transforms.Normalize(MEAN, STD)
    imgs = [tf(Image.open(os.path.join(args.data_dir, p)).convert("RGB")) for p in paths]

    results = {}  # label -> list of (overlay, pred, prob)
    rows = [{"path": p, "label": label_of.get(p, "?")} for p in paths]
    classes = None
    for label, run_dir in runs:
        model, classes = load_run(run_dir, device)
        print(f"[gradcam] {label}: {type(model).__name__} from {run_dir}")
        results[label] = []
        for i, (p, im) in enumerate(zip(paths, imgs)):
            x = norm(im)[None].to(device).requires_grad_(False)
            tgt = None
            if args.target == "label" and p in label_of:
                tgt = classes.index(label_of[p])
            cam, probs = gradcam(model, x, tgt, layer_of[label])
            pred = classes[int(probs.argmax())]
            results[label].append((overlay(im.permute(1, 2, 0).numpy(), cam), pred,
                                   float(probs.max())))
            rows[i][f"{label}_pred"] = pred
            rows[i][f"{label}_prob"] = round(float(probs.max()), 4)
        del model
        torch.cuda.empty_cache()

    pd.DataFrame(rows).to_csv(os.path.join(args.out, "gradcam_images.csv"), index=False)
    labels = [r[0] for r in runs]
    per = args.rows_per_figure
    for k in range(0, len(paths), per):
        chunk = list(range(k, min(k + per, len(paths))))
        if args.compact:
            fig, axes = plt.subplots(len(chunk), len(labels) + 1,
                                     figsize=(1.9 * (len(labels) + 1), 1.95 * len(chunk) + 0.3),
                                     squeeze=False)
            for r, i in enumerate(chunk):
                truth = label_of.get(paths[i], "?")
                ax = axes[r][0]
                ax.imshow(imgs[i].permute(1, 2, 0).numpy())
                ax.set_ylabel(f"({chr(97 + r)}) {truth}", fontsize=10)
                for c, lab in enumerate(labels, start=1):
                    ov, pred, prob = results[lab][i]
                    ax = axes[r][c]
                    ax.imshow(ov)
                    wrong = truth not in ("?", pred)
                    ax.text(4, 218, f"{pred} {prob:.2f}", fontsize=7.5, va="bottom",
                            color="white", bbox=dict(boxstyle="square,pad=0.2", lw=0,
                                                     fc="red" if wrong else "black", alpha=0.75))
                    if wrong:
                        for sp in ax.spines.values():
                            sp.set_edgecolor("red")
                            sp.set_linewidth(2)
            axes[0][0].set_title("Input", fontsize=10)
            for c, lab in enumerate(labels, start=1):
                axes[0][c].set_title(lab, fontsize=10)
            for ax in axes.flat:
                ax.set_xticks([])
                ax.set_yticks([])
            fig.tight_layout(pad=0.3, w_pad=0.2, h_pad=0.2)
            out = os.path.join(args.out, f"gradcam_{k // per:02d}.png")
            fig.savefig(out, dpi=300)
            fig.savefig(out[:-4] + ".pdf")
            plt.close(fig)
            print(f"[gradcam] wrote {out} (+ .pdf)")
            continue
        fig, axes = plt.subplots(len(chunk), len(labels) + 1,
                                 figsize=(2.4 * (len(labels) + 1), 2.5 * len(chunk)), squeeze=False)
        for r, i in enumerate(chunk):
            ax = axes[r][0]
            ax.imshow(imgs[i].permute(1, 2, 0).numpy())
            ax.set_title(f"label: {label_of.get(paths[i], '?')}", fontsize=9)
            ax.set_ylabel(os.path.basename(paths[i])[:22], fontsize=7)
            for c, lab in enumerate(labels, start=1):
                ov, pred, prob = results[lab][i]
                ax = axes[r][c]
                ax.imshow(ov)
                wrong = label_of.get(paths[i]) not in (None, pred)
                ax.set_title(f"{lab}\n{pred} {prob:.2f}", fontsize=8,
                             color="red" if wrong else "black")
        for ax in axes.flat:
            ax.set_xticks([])
            ax.set_yticks([])
        fig.tight_layout()
        out = os.path.join(args.out, f"gradcam_{k // per:02d}.png")
        fig.savefig(out, dpi=150)
        plt.close(fig)
        print(f"[gradcam] wrote {out}")


if __name__ == "__main__":
    main()
