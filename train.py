"""Train one configuration with one seed, then evaluate the best checkpoint.

Examples
--------
# proposed sandwich (12 Mamba - 2 attention - 12 Mamba - 2 attention)
python train.py --arch hybrid --schedule M12-A2-M12-A2 --seed 0 --run-name sandwich_12-2-12-2

# pure Vim-tiny baseline
python train.py --arch vim --seed 0 --run-name vim_tiny

# ViT / CNN baselines from timm
python train.py --arch timm:deit_tiny_patch16_224 --seed 0 --run-name deit_tiny

Outputs go to  OUT_DIR/RUN_NAME/seed<seed>/ :
    metrics.json, predictions_<split>.csv, best.ckpt, lightning logs (TensorBoard)
"""
import argparse
import json
import os
import time

import lightning as L
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger, TensorBoardLogger
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)

from src.data import class_counts, make_loaders
from src.models import build_model


def get_args():
    ap = argparse.ArgumentParser()
    # data
    ap.add_argument("--data-dir", required=True, help="folder with one sub-folder per class")
    ap.add_argument("--split-csv", default="splits/splits.csv")
    ap.add_argument("--legacy-split", action="store_true",
                    help="use a random stratified 80/20 split (no test set), for comparison only")
    ap.add_argument("--aug", default="basic", choices=["basic", "strong"])
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    # model
    ap.add_argument("--arch", default="hybrid", help="'vim', 'hybrid' or 'timm:<model_name>'")
    ap.add_argument("--vim-dir", default=os.environ.get("VIM_DIR", "third_party/Vim/vim"))
    ap.add_argument("--vim-ckpt", default=os.environ.get("VIM_CKPT", "checkpoints/vim_t_midclstok_76p1acc.pth"))
    ap.add_argument("--schedule", default="M12-A2-M12-A2")
    ap.add_argument("--mode", default="insert", choices=["insert", "replace"])
    ap.add_argument("--num-heads", type=int, default=8)
    ap.add_argument("--attn-drop", type=float, default=0.2)
    ap.add_argument("--mlp-ratio", type=float, default=0.0, help="0 = attention-only block (paper); 4 = ViT block")
    ap.add_argument("--attn-init", default="zero",
                    help="'zero' (identity at start, paper) or 'deit' (copy pretrained DeiT-Tiny blocks; needs --num-heads 3)")
    ap.add_argument("--ls-init", type=float, default=0.1,
                    help="LayerScale start value for DeiT-initialised blocks")
    ap.add_argument("--cls-pos", default="middle", choices=["middle", "start"],
                    help="'middle' matches the midclstok checkpoint (paper); 'start' puts it first")
    ap.add_argument("--pool", default="mean", choices=["mean", "cls"])
    ap.add_argument("--norm-after-tail-attn", action="store_true")
    ap.add_argument("--head-drop", type=float, default=0.2)
    # optimisation
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--backbone-lr-mult", type=float, default=0.1)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--freeze-epochs", type=int, default=3, help="epochs with pretrained weights frozen")
    ap.add_argument("--sched", default="none", choices=["none", "cosine"])
    ap.add_argument("--warmup-epochs", type=int, default=2)
    ap.add_argument("--label-smoothing", type=float, default=0.0)
    ap.add_argument("--class-weights", default="auto",
                    help="'auto' (max_count/count from the training split), 'none', or a comma list in class order, e.g. 1.0,1.35")
    ap.add_argument("--max-epochs", type=int, default=45)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--monitor", default="val_loss", choices=["val_loss", "val_acc"])
    ap.add_argument("--precision", default="16-mixed")
    ap.add_argument("--seed", type=int, default=0)
    # output
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--no-throughput", action="store_true")
    ap.add_argument("--no-test", action="store_true",
                    help="screening: do not evaluate the test split (keeps it untouched)")
    return ap.parse_args()


class LitClassifier(L.LightningModule):
    def __init__(self, net, args, class_weights):
        super().__init__()
        self.net, self.args = net, args
        self.register_buffer("class_weights", class_weights)
        self.save_hyperparameters({k: v for k, v in vars(args).items()})

    def forward(self, x):
        return self.net(x)

    def _loss(self, logits, y):
        w = self.class_weights if self.class_weights.numel() else None
        return F.cross_entropy(logits.float(), y, weight=w,
                               label_smoothing=self.args.label_smoothing)

    def training_step(self, batch, _):
        x, y = batch
        logits = self(x)
        loss = self._loss(logits, y)
        self.log("train_loss", loss, prog_bar=True, on_epoch=True, on_step=False)
        self.log("train_acc", (logits.argmax(1) == y).float().mean(), prog_bar=True,
                 on_epoch=True, on_step=False)
        return loss

    def validation_step(self, batch, _):
        x, y = batch
        logits = self(x)
        self.log("val_loss", self._loss(logits, y), prog_bar=True, on_epoch=True)
        self.log("val_acc", (logits.argmax(1) == y).float().mean(), prog_bar=True, on_epoch=True)

    def on_train_epoch_start(self):
        """Phase 1: freeze pretrained weights for the first N epochs; phase 2: fine-tune all."""
        frozen = self.current_epoch < self.args.freeze_epochs
        pre, _ = self.net.param_groups()
        for p in pre:
            p.requires_grad_(not frozen)
        if frozen:
            for m in self.net.pretrained_modules():
                m.eval()

    def configure_optimizers(self):
        pre, new = self.net.param_groups()
        opt = torch.optim.AdamW([
            {"params": pre, "lr": self.args.lr * self.args.backbone_lr_mult},
            {"params": new, "lr": self.args.lr},
        ], weight_decay=self.args.weight_decay)
        if self.args.sched == "none":
            return opt
        total = self.trainer.estimated_stepping_batches
        warm = int(total * self.args.warmup_epochs / max(1, self.args.max_epochs))

        def lr_lambda(step):
            if step < warm:
                return (step + 1) / max(1, warm)
            prog = (step - warm) / max(1, total - warm)
            return 0.5 * (1 + np.cos(np.pi * min(1.0, prog)))

        sch = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
        return {"optimizer": opt, "lr_scheduler": {"scheduler": sch, "interval": "step"}}


@torch.no_grad()
def predict(model, loader, device, amp=True):
    model.eval().to(device)
    ys, ps, probs = [], [], []
    for x, y in loader:
        with torch.autocast(device_type=device.type, dtype=torch.float16,
                            enabled=amp and device.type == "cuda"):
            logits = model(x.to(device, non_blocking=True))
        pr = logits.float().softmax(1).cpu()
        ys.append(y)
        ps.append(pr.argmax(1))
        probs.append(pr)
    return torch.cat(ys).numpy(), torch.cat(ps).numpy(), torch.cat(probs).numpy()


def metrics_for(y, p, classes):
    prec, rec, f1, sup = precision_recall_fscore_support(y, p, labels=range(len(classes)),
                                                         zero_division=0)
    return {
        "acc": float(accuracy_score(y, p)),
        "macro_f1": float(f1_score(y, p, average="macro")),
        "per_class": {c: {"precision": float(prec[i]), "recall": float(rec[i]),
                          "f1": float(f1[i]), "support": int(sup[i])}
                      for i, c in enumerate(classes)},
        "confusion_matrix": confusion_matrix(y, p, labels=range(len(classes))).tolist(),
        "n": int(len(y)),
    }


@torch.no_grad()
def throughput(model, device, batch=32, iters=30):
    if device.type != "cuda":
        return None
    model.eval().to(device)
    x = torch.randn(batch, 3, 224, 224, device=device)
    with torch.autocast("cuda", dtype=torch.float16):
        for _ in range(10):
            model(x)
        torch.cuda.synchronize()
        t = time.time()
        for _ in range(iters):
            model(x)
        torch.cuda.synchronize()
    return batch * iters / (time.time() - t)


def main():
    args = get_args()
    L.seed_everything(args.seed, workers=True)
    run_name = args.run_name or (args.arch.replace(":", "_") if args.arch != "hybrid"
                                 else f"hybrid_{args.schedule}_{args.mode}")
    out = os.path.join(args.out_dir, run_name, f"seed{args.seed}")
    os.makedirs(out, exist_ok=True)

    loaders, classes, names = make_loaders(args.data_dir, args.split_csv, args.batch_size,
                                           args.workers, args.aug, legacy=args.legacy_split)
    print(f"classes: {classes}  sizes: { {k: len(v.dataset) for k, v in loaders.items()} }")

    if args.class_weights == "none":
        cw = torch.tensor([])
    elif args.class_weights == "auto":
        cnt = class_counts(loaders["train"]).float()
        cw = cnt.max() / cnt
    else:
        cw = torch.tensor([float(v) for v in args.class_weights.split(",")])
        if len(cw) != len(classes):
            raise SystemExit(f"--class-weights has {len(cw)} values but there are {len(classes)} classes {classes}")
    print(f"class weights: {cw.tolist()}")

    net = build_model(args, num_classes=len(classes))
    n_params = sum(p.numel() for p in net.parameters())
    print(f"params: {n_params / 1e6:.2f} M")
    lit = LitClassifier(net, args, cw)

    ckpt_cb = ModelCheckpoint(dirpath=out, filename="best", monitor=args.monitor,
                              mode="min" if args.monitor == "val_loss" else "max",
                              save_top_k=1)
    callbacks = [ckpt_cb, EarlyStopping(monitor=args.monitor, patience=args.patience,
                                        mode="min" if args.monitor == "val_loss" else "max")]
    trainer = L.Trainer(max_epochs=args.max_epochs, accelerator="auto", devices=1,
                        precision=args.precision if torch.cuda.is_available() else "32-true",
                        callbacks=callbacks, deterministic=False, log_every_n_steps=20,
                        logger=[TensorBoardLogger(out, name="tb"), CSVLogger(out, name="csv", flush_logs_every_n_steps=1)],
                        enable_progress_bar=True)
    t0 = time.time()
    trainer.fit(lit, train_dataloaders=loaders["train"], val_dataloaders=loaders["val"])
    train_time = time.time() - t0

    # ---- evaluate the BEST checkpoint (not the last epoch) ----
    best = torch.load(ckpt_cb.best_model_path, map_location="cpu", weights_only=False)
    lit.load_state_dict(best["state_dict"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results = {
        "run_name": run_name, "seed": args.seed, "args": vars(args), "classes": classes,
        "params_M": n_params / 1e6, "best_epoch": int(best["epoch"]),
        "epochs_run": int(trainer.current_epoch), "train_time_s": train_time,
    }
    eval_splits = ["val"] + ([] if args.no_test else ["test"])
    for split in [s for s in eval_splits if s in loaders]:
        y, p, pr = predict(lit.net, loaders[split], device)
        results[split] = metrics_for(y, p, classes)
        pd.DataFrame({"path": names[split], "label": [classes[i] for i in y],
                      "pred": [classes[i] for i in p],
                      **{f"prob_{c}": pr[:, i] for i, c in enumerate(classes)}}
                     ).to_csv(os.path.join(out, f"predictions_{split}.csv"), index=False)
        print(f"[{split}] acc={results[split]['acc']:.4f} macro_f1={results[split]['macro_f1']:.4f}")
    if not args.no_throughput:
        results["throughput_img_s"] = throughput(lit.net, device)
    with open(os.path.join(out, "metrics.json"), "w") as f:
        json.dump(results, f, indent=1)
    print(f"saved {out}/metrics.json")


if __name__ == "__main__":
    main()
