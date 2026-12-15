"""How much does each inserted attention block contribute? (no retraining needed)

For every attention block of a trained Vim-attention hybrid, on the validation and test images:
  rel_update  mean over images and tokens of ||block(x) - x|| / ||x||  (how far the block moves
              the residual stream; 0 = the block is still the identity it was initialised as)
  wo_norm     Frobenius norm of the attention output projection W^O (0 at initialisation)
  knockout    accuracy drop when ONLY this block is replaced by the identity
              (positive = the model relies on the block)

Example (run from ~/solar_vim, venv active):
    R=results_tuned_2class
    python block_contribution.py --data-dir $HOME/solar_vim/data2c \
        --runs "M12-A2-M12-A2=$R/s12-2-12-2_t" "M12-A4-M12=$R/m12-4-12_t" \
               "M12-A4-M12 MLP=$R/m12-4-12_mlp_t" \
        --out figures/block_contribution

Each --runs entry is  label=<experiment folder>; every seed*/ subfolder is used.
Writes <out>.csv (one row per run, seed and block) and <out>_summary.csv / .md (mean over seeds).
Note: blocks after the last Mamba stage act on the final-normalised stream, so rel_update is
comparable between blocks at the same position; the knockout drop is comparable everywhere.
"""
import argparse
import glob
import os

import pandas as pd
import torch
from PIL import Image
from torchvision import transforms

from gradcam import load_run
from src.data import MEAN, STD
from src.models import AttentionBlock, HybridVim


def load_images(run_dir, data_dir):
    frames = []
    for split in ("val", "test"):
        f = os.path.join(run_dir, f"predictions_{split}.csv")
        d = pd.read_csv(f)[["path", "label"]]
        d["split"] = split
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                             transforms.Normalize(MEAN, STD)])
    x = torch.stack([tf(Image.open(os.path.join(data_dir, p)).convert("RGB")) for p in df.path])
    return df, x


def block_names(model):
    """[(name, module)] for every AttentionBlock, named by position in the schedule."""
    out, done = [], 0
    for kind, stage in zip(model.kinds, model.stages):
        if kind == "M":
            done += len(stage)
            continue
        for j, blk in enumerate(stage):
            if isinstance(blk, AttentionBlock):
                out.append((f"after M{done} #{j + 1}", blk))
    return out


@torch.no_grad()
def evaluate(model, x, y, device, bs, knock=None, stats=None):
    """Accuracy; optionally replace block `knock` by the identity and/or collect rel_update."""
    hooks = []
    if knock is not None:
        hooks.append(knock.register_forward_hook(lambda m, i, o: i[0]))
    if stats is not None:
        for name, blk in stats["blocks"]:
            def hook(m, i, o, name=name):
                xin, xout = i[0].float(), o.float()
                r = (xout - xin).norm(dim=-1) / xin.norm(dim=-1).clamp_min(1e-6)  # [B, L]
                stats["sum"][name] += float(r.mean(dim=1).sum())
            hooks.append(blk.register_forward_hook(hook))
    correct = 0
    for k in range(0, len(x), bs):
        xb = x[k:k + bs].to(device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            pred = model(xb).argmax(1).cpu()
        correct += int((pred == y[k:k + bs]).sum())
    for h in hooks:
        h.remove()
    return 100.0 * correct / len(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--runs", nargs="+", required=True, help="label=experiment_folder ...")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--out", default="figures/block_contribution")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    rows = []
    for spec in args.runs:
        label, exp = spec.split("=", 1)
        for seed_dir in sorted(glob.glob(os.path.join(exp, "seed*"))):
            model, classes = load_run(seed_dir, device)
            if not isinstance(model, HybridVim):
                print(f"[skip] {seed_dir}: not a hybrid")
                continue
            df, x = load_images(seed_dir, args.data_dir)
            y = torch.tensor([classes.index(c) for c in df.label])
            blocks = block_names(model)
            stats = {"blocks": blocks, "sum": {n: 0.0 for n, _ in blocks}}
            full = evaluate(model, x, y, device, args.batch_size, stats=stats)
            for name, blk in blocks:
                acc_wo = evaluate(model, x, y, device, args.batch_size, knock=blk)
                rows.append({
                    "model": label, "seed": os.path.basename(seed_dir), "block": name,
                    "rel_update": stats["sum"][name] / len(x),
                    "wo_norm": float(blk.attn.out_proj.weight.detach().norm()),
                    "acc_full": full, "acc_without": acc_wo, "knockout_drop": full - acc_wo,
                })
            print(f"[done] {label} {os.path.basename(seed_dir)}: acc {full:.2f}  "
                  + "  ".join(f"{r['block']}: {r['knockout_drop']:+.2f}"
                              for r in rows if r["model"] == label
                              and r["seed"] == os.path.basename(seed_dir)))
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

    d = pd.DataFrame(rows)
    d.to_csv(args.out + ".csv", index=False)
    order = {b: i for i, b in enumerate(dict.fromkeys(d.block))}
    s = (d.groupby(["model", "block"], sort=False)
           .agg(rel_update=("rel_update", "mean"), rel_update_sd=("rel_update", "std"),
                wo_norm=("wo_norm", "mean"),
                knockout_drop=("knockout_drop", "mean"), knockout_sd=("knockout_drop", "std"),
                seeds=("seed", "count"))
           .reset_index())
    s.to_csv(args.out + "_summary.csv", index=False)
    lines = ["| Model | Block | Rel. update | ‖W^O‖ | Acc. drop without block (points) |",
             "|---|---|---|---|---|"]
    for _, r in s.iterrows():
        lines.append(f"| {r.model} | {r.block} | {r.rel_update:.3f} ± {r.rel_update_sd:.3f} | "
                     f"{r.wo_norm:.2f} | {r.knockout_drop:+.2f} ± {r.knockout_sd:.2f} |")
    open(args.out + "_summary.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwrote {args.out}.csv, {args.out}_summary.csv and {args.out}_summary.md "
          f"({len(x)} val+test images per run)")


if __name__ == "__main__":
    main()
