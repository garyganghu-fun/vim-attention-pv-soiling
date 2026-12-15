"""Quick sanity check after setup (needs the GPU; takes < 1 minute).

python check_setup.py --vim-dir third_party/Vim/vim --vim-ckpt checkpoints/vim_t_midclstok_76p1acc.pth \
                      [--data-dir data/data2c]

1. Loads Vim-tiny + checkpoint and runs a forward pass.
2. Confirms the HybridVim re-implementation of Vim's forward ("M24", cls in the middle,
   cls pooling) gives the same features as the official forward_features - i.e. the hybrid
   wrapper feeds the pretrained layers correctly.
3. Builds every ablation schedule and prints parameter counts.
"""
import argparse
import copy
import os

import torch

from src.models import HybridVim, OfficialVim, load_vim_backbone

ap = argparse.ArgumentParser()
ap.add_argument("--vim-dir", default=os.environ.get("VIM_DIR", "third_party/Vim/vim"))
ap.add_argument("--vim-ckpt", default=os.environ.get("VIM_CKPT", "checkpoints/vim_t_midclstok_76p1acc.pth"))
ap.add_argument("--data-dir", default=None)
args = ap.parse_args()

assert torch.cuda.is_available(), "No GPU visible to PyTorch"
dev = torch.device("cuda")
print("GPU:", torch.cuda.get_device_name(0))

vim = load_vim_backbone(args.vim_dir, args.vim_ckpt)
x = torch.randn(4, 3, 224, 224, device=dev)

official = OfficialVim(copy.deepcopy(vim)).to(dev).eval()
replica = HybridVim(copy.deepcopy(vim), schedule="M24", cls_pos="middle", pool="cls").to(dev).eval()
with torch.no_grad():
    a = official.vim.forward_features(x).float()
    b = replica.forward_features(x).float()
diff = (a - b).abs().max().item()
print(f"official vs re-implemented Vim forward: max abs diff = {diff:.2e}")
print("  OK" if diff < 1e-2 else "  WARNING: forward replica differs - report this")

for sched, mode in [("M12-A2-M12-A2", "insert"), ("M12-A1-M12-A1", "insert"), ("M24-A4", "insert"),
                    ("M12-A4-M12", "insert"), ("M6-A1-M6-A1-M6-A1-M6-A1", "insert"),
                    ("M5-A1-M5-A1-M5-A1-M5-A1", "replace")]:
    m = HybridVim(copy.deepcopy(vim), schedule=sched, mode=mode).to(dev).eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        out = m(x)
    n = sum(p.numel() for p in m.parameters()) / 1e6
    print(f"{sched:28s} {mode:8s} out {tuple(out.shape)}  params {n:.2f} M")

if args.data_dir:
    for c in sorted(os.listdir(args.data_dir)):
        p = os.path.join(args.data_dir, c)
        if os.path.isdir(p):
            print(f"class '{c}': {len(os.listdir(p))} files")
print("setup check finished")
