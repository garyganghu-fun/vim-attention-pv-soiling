"""Model definitions for the hybrid Vision Mamba (Vim) + attention experiments.

Every Vim-based variant is described by a *schedule* string, e.g.

    M24                 pure Vim-tiny (24 Mamba layers)
    M12-A2-M12-A2       the proposed sandwich (12 Mamba, 2 attention, 12 Mamba, 2 attention)
    M24-A4              4 attention blocks after all Mamba layers ("attention at the end")
    M6-A1-M6-A1-M6-A1-M6-A1   evenly spread

`mode="insert"` adds attention blocks on top of the 24 pretrained Mamba layers (depth grows).
`mode="replace"` makes each attention block take the place of one pretrained Mamba layer,
so total depth stays 24 (e.g. "M5-A1-M5-A1-M5-A1-M5-A1").
"""
import os
import re
import sys

import torch
import torch.nn as nn


# --------------------------------------------------------------------------------------
# Vim backbone loading
# --------------------------------------------------------------------------------------
VIM_BUILDER = "vim_tiny_patch16_224_bimambav2_final_pool_mean_abs_pos_embed_with_midclstok_div2"


def load_vim_backbone(vim_dir: str, ckpt_path: str):
    """Build Vim-tiny (mid-cls-token) and load the ImageNet checkpoint.

    vim_dir: the folder that contains models_mamba.py and rope.py (the inner `vim/` folder of
    the official hustvl/Vim repo). It is put first on sys.path so that `from rope import *`
    inside models_mamba.py picks up Vim's own rope.py, not the unrelated PyPI package `rope`.
    """
    vim_dir = os.path.abspath(vim_dir)
    if vim_dir not in sys.path:
        sys.path.insert(0, vim_dir)
    import models_mamba  # noqa: E402  (from the Vim repo)

    model = getattr(models_mamba, VIM_BUILDER)()
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = state.get("model", state)
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"[vim] loaded {ckpt_path}")
    print(f"[vim] missing keys: {len(missing)} {missing[:5]}")
    print(f"[vim] unexpected keys: {len(unexpected)} {unexpected[:5]}")
    return model


# --------------------------------------------------------------------------------------
# Attention block that gets inserted between / after Mamba stages
# --------------------------------------------------------------------------------------
class AttentionBlock(nn.Module):
    """Pre-norm multi-head self-attention block (optionally with a ViT-style MLP).

    Output projections are zero-initialised, so a freshly inserted block is an identity
    mapping and the pretrained Vim features are not disturbed at the start of training.
    mlp_ratio=0 gives an attention-only block (used in the paper).
    """

    def __init__(self, dim, num_heads=8, attn_drop=0.2, mlp_ratio=0.0, drop=0.0,
                 ls_init=None):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=attn_drop, batch_first=True)
        nn.init.zeros_(self.attn.out_proj.weight)
        nn.init.zeros_(self.attn.out_proj.bias)
        self.mlp = None
        if mlp_ratio and mlp_ratio > 0:
            hidden = int(dim * mlp_ratio)
            self.norm2 = nn.LayerNorm(dim)
            self.mlp = nn.Sequential(
                nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(drop),
                nn.Linear(hidden, dim), nn.Dropout(drop),
            )
            nn.init.zeros_(self.mlp[3].weight)
            nn.init.zeros_(self.mlp[3].bias)
        # LayerScale (used with pretrained DeiT weights): small learnable per-channel gate so
        # the copied block starts close to identity without throwing its weights away.
        self.gamma1 = self.gamma2 = None
        if ls_init is not None:
            self.gamma1 = nn.Parameter(torch.full((dim,), float(ls_init)))
            if self.mlp is not None:
                self.gamma2 = nn.Parameter(torch.full((dim,), float(ls_init)))

    @torch.no_grad()
    def load_from_timm_block(self, blk):
        """Copy weights from a timm ViT/DeiT block (same width and number of heads)."""
        self.norm1.load_state_dict(blk.norm1.state_dict())
        # timm's fused qkv uses the same [q; k; v] row layout as nn.MultiheadAttention
        self.attn.in_proj_weight.copy_(blk.attn.qkv.weight)
        self.attn.in_proj_bias.copy_(blk.attn.qkv.bias)
        self.attn.out_proj.weight.copy_(blk.attn.proj.weight)
        self.attn.out_proj.bias.copy_(blk.attn.proj.bias)
        if self.mlp is not None:
            self.norm2.load_state_dict(blk.norm2.state_dict())
            self.mlp[0].load_state_dict(blk.mlp.fc1.state_dict())
            self.mlp[3].load_state_dict(blk.mlp.fc2.state_dict())

    def forward(self, x):  # x: [B, L, D]
        h = self.norm1(x)
        a = self.attn(h, h, h, need_weights=False)[0]
        x = x + (a if self.gamma1 is None else self.gamma1 * a)
        if self.mlp is not None:
            m = self.mlp(self.norm2(x))
            x = x + (m if self.gamma2 is None else self.gamma2 * m)
        return x


def init_attention_from_deit(model, name="deit_tiny_patch16_224"):
    """Initialise every inserted attention block from a pretrained timm DeiT/ViT block.
    Each block takes the DeiT block at the same relative depth (e.g. a block placed halfway
    through the hybrid gets DeiT block ~6 of 12)."""
    import timm
    deit = timm.create_model(name, pretrained=True)
    src = list(deit.blocks)
    attn_blocks, depth_pos, pos = [], [], 0
    for kind, stage in zip(model.kinds, model.stages):
        for blk in stage:
            if kind == "A":
                attn_blocks.append(blk)
                depth_pos.append(pos)
            pos += 1
    total = max(1, pos - 1)
    for blk, p in zip(attn_blocks, depth_pos):
        j = min(len(src) - 1, round(p / total * (len(src) - 1)))
        if blk.attn.num_heads != src[j].attn.num_heads or blk.attn.embed_dim != deit.embed_dim:
            raise ValueError(f"{name} has {src[j].attn.num_heads} heads / width {deit.embed_dim}; "
                             f"use --num-heads {src[j].attn.num_heads}")
        blk.load_from_timm_block(src[j])
        print(f"[attn-init] hybrid layer {p} <- {name} block {j}")


def parse_schedule(schedule: str):
    """'M12-A2-M12-A2' -> [('M', 12), ('A', 2), ('M', 12), ('A', 2)]"""
    segs = []
    for tok in schedule.upper().replace(" ", "").split("-"):
        m = re.fullmatch(r"([MA])(\d+)", tok)
        if not m:
            raise ValueError(f"Bad schedule token '{tok}' in '{schedule}'")
        segs.append((m.group(1), int(m.group(2))))
    return segs


# --------------------------------------------------------------------------------------
# Hybrid Vim + attention network
# --------------------------------------------------------------------------------------
class HybridVim(nn.Module):
    """Vim-tiny with attention blocks placed according to a schedule.

    cls_pos: 'middle' matches how the midclstok checkpoint was pretrained (cls token inserted
             at position M//2 before the positional embedding). 'start' reproduces the
             alternative that puts the cls token first.
    pool:    'mean' averages all tokens (paper); 'cls' uses the cls token
             (official Vim behaviour).
    norm_before_tail_attn: if the schedule ends with attention, apply Vim's final norm before
             those blocks (paper); otherwise norm after them.
    """

    def __init__(self, vim, schedule="M12-A2-M12-A2", mode="insert", num_heads=8,
                 attn_drop=0.2, mlp_ratio=0.0, cls_pos="middle", pool="mean",
                 norm_before_tail_attn=True, num_classes=2, head_drop=0.2, ls_init=None):
        super().__init__()
        assert mode in ("insert", "replace")
        assert cls_pos in ("middle", "start")
        assert pool in ("mean", "cls")
        self.embed_dim = vim.embed_dim
        self.cls_pos, self.pool = cls_pos, pool

        # Take the pieces of the pretrained backbone we need (so unused layers in
        # 'replace' mode are not registered as parameters).
        self.patch_embed = vim.patch_embed
        self.cls_token = vim.cls_token
        self.pos_embed = vim.pos_embed
        self.pos_drop = vim.pos_drop
        self.norm_f = vim.norm_f

        layers = list(vim.layers)
        segs = parse_schedule(schedule)
        self.kinds, stages, idx = [], [], 0
        for kind, n in segs:
            if kind == "M":
                stages.append(nn.ModuleList(layers[idx:idx + n]))
                idx += n
            else:
                stages.append(nn.ModuleList([
                    AttentionBlock(self.embed_dim, num_heads, attn_drop, mlp_ratio, ls_init=ls_init)
                    for _ in range(n)]))
                if mode == "replace":
                    idx += n  # this attention block takes the slot of one Mamba layer
            self.kinds.append(kind)
        if idx != len(layers):
            raise ValueError(
                f"Schedule '{schedule}' ({mode}) uses {idx} of {len(layers)} pretrained layers; "
                f"they must add up to {len(layers)}.")
        self.stages = nn.ModuleList(stages)
        self.tail_attn = self.kinds[-1] == "A"
        self.norm_before_tail_attn = norm_before_tail_attn
        self.head_drop = nn.Dropout(head_drop)
        self.classifier = nn.Linear(self.embed_dim, num_classes)
        self.capture = None      # set to a list to record token features (Grad-CAM)
        self.cls_index = None

    # parameter groups: pretrained vs newly added
    def param_groups(self):
        new_ids = {id(p) for p in self.classifier.parameters()}
        for kind, st in zip(self.kinds, self.stages):
            if kind == "A":
                new_ids |= {id(p) for p in st.parameters()}
        pre = [p for p in self.parameters() if id(p) not in new_ids]
        new = [p for p in self.parameters() if id(p) in new_ids]
        return pre, new

    def pretrained_modules(self):
        mods = [self.patch_embed, self.norm_f]
        mods += [st for k, st in zip(self.kinds, self.stages) if k == "M"]
        return mods

    def _final_norm(self, x):
        return self.norm_f(x.to(dtype=self.norm_f.weight.dtype))

    def forward_features(self, x):
        x = self.patch_embed(x)                       # [B, 196, D]
        B, M, _ = x.shape
        cls = self.cls_token.expand(B, -1, -1)
        pos = M // 2 if self.cls_pos == "middle" else 0
        x = torch.cat((x[:, :pos], cls, x[:, pos:]), dim=1)   # [B, 197, D]
        x = self.pos_drop(x + self.pos_embed)

        hidden, residual = x, None
        n = len(self.stages)
        normed = False
        for i, (kind, stage) in enumerate(zip(self.kinds, self.stages)):
            if kind == "M":
                for j, layer in enumerate(stage):
                    hidden, residual = layer(hidden, residual)
                    if self.capture is not None and j == len(stage) - 2:
                        # Grad-CAM: the residual stream INPUT to this stage's last Mamba layer.
                        # (The stream a layer returns is a side output of its fused add+norm, so
                        # gradients through that layer's mixer do not reach it; its input does.)
                        self.capture.append((f"mamba_stage{i}", residual))
            else:
                # merge Mamba's separate residual stream into one tensor for attention
                stream = hidden if residual is None else hidden + residual
                if i == n - 1 and self.norm_before_tail_attn:
                    stream = self._final_norm(stream)
                    normed = True
                for blk in stage:
                    stream = blk(stream)
                if self.capture is not None:   # for Grad-CAM (gradcam.py)
                    self.capture.append((f"attn_stage{i}", stream))
                hidden, residual = stream, None
        if not normed:
            stream = hidden if residual is None else hidden + residual
            hidden = self._final_norm(stream)
        if self.capture is not None:
            self.capture.append(("final", hidden))
            self.cls_index = pos

        if self.pool == "cls":
            return hidden[:, pos]
        return hidden.mean(dim=1)

    def forward(self, x):
        return self.classifier(self.head_drop(self.forward_features(x)))


class OfficialVim(nn.Module):
    """Pure Vim-tiny using the repo's own forward_features (cls-token output).
    Plain Vim-Tiny baseline: pretrained Vim with a new linear head."""

    def __init__(self, vim, num_classes=2, head_drop=0.2):
        super().__init__()
        vim.head = nn.Identity()  # drop the unused 1000-class ImageNet head
        self.vim = vim
        self.embed_dim = vim.embed_dim
        self.head_drop = nn.Dropout(head_drop)
        self.classifier = nn.Linear(vim.embed_dim, num_classes)

    def param_groups(self):
        new = list(self.classifier.parameters())
        ids = {id(p) for p in new}
        return [p for p in self.parameters() if id(p) not in ids], new

    def pretrained_modules(self):
        return [self.vim]

    def forward(self, x):
        return self.classifier(self.head_drop(self.vim.forward_features(x)))


class TimmModel(nn.Module):
    """Pretrained timm baseline (e.g. deit_tiny_patch16_224, vit_small_patch16_224,
    convnext_tiny, efficientnet_b0, resnet50)."""

    def __init__(self, name, num_classes=2, head_drop=0.2):
        super().__init__()
        import timm
        self.net = timm.create_model(name, pretrained=True, num_classes=num_classes,
                                     drop_rate=head_drop)

    def param_groups(self):
        head = self.net.get_classifier()
        new = list(head.parameters())
        ids = {id(p) for p in new}
        return [p for p in self.parameters() if id(p) not in ids], new

    def pretrained_modules(self):
        return [self.net]

    def forward(self, x):
        return self.net(x)


def build_model(args, num_classes=2):
    """args.arch: 'vim' (official pure Vim), 'hybrid' (schedule-based), or 'timm:<name>'."""
    if args.arch.startswith("timm:"):
        return TimmModel(args.arch.split(":", 1)[1], num_classes=num_classes, head_drop=args.head_drop)
    vim = load_vim_backbone(args.vim_dir, args.vim_ckpt)
    if args.arch == "vim":
        return OfficialVim(vim, num_classes=num_classes, head_drop=args.head_drop)
    if args.arch == "hybrid":
        deit = args.attn_init.startswith("deit")
        model = HybridVim(vim, schedule=args.schedule, mode=args.mode, num_heads=args.num_heads,
                          attn_drop=args.attn_drop, mlp_ratio=args.mlp_ratio,
                          cls_pos=args.cls_pos, pool=args.pool,
                          norm_before_tail_attn=not args.norm_after_tail_attn,
                          num_classes=num_classes, head_drop=args.head_drop,
                          ls_init=args.ls_init if deit else None)
        if deit:
            name = "deit_tiny_patch16_224" if args.attn_init == "deit" else args.attn_init.split(":", 1)[1]
            init_attention_from_deit(model, name)
        return model
    raise ValueError(f"unknown arch {args.arch}")
