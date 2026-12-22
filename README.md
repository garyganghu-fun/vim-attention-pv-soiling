# Vision Mamba and attention-augmented Vision Mamba for solar panel soiling classification

Code, data splits and results for the paper

> **Evaluating Vision Mamba and Attention-Augmented Mamba Models for Solar Panel Soiling Classification: A Comparison with CNNs and Transformers.**
> Manuscript submitted to *Mathematics* (MDPI), 2026. The full citation will be added on publication.

The repository contains everything needed to reproduce the tables and figures: the model code
(Vim-Tiny with inserted, zero-initialised self-attention blocks), the training and evaluation
scripts, the exact configuration files, the duplicate-aware and scene-aware splits, and the
per-image predictions of every run. Images and model checkpoints are **not** included (see
[Data](#data)).

## Contents

```
src/models.py            Vim loader, Vim-attention hybrid (schedule notation, e.g. M12-A2-M12-A2), baselines
src/data.py              data loading from a split file, augmentation
train.py                 train one configuration with one seed; evaluates the best checkpoint
run_ablation.sh          all configurations of a config file x seeds, then summarize.py
summarize.py             mean ± s.d. over seeds  ->  <results>/summary.{csv,md}
configs/                 the configuration files used in the paper (one line per model)
make_split.py            perceptual-hash duplicate groups + duplicate-aware 70/15/15 split
make_scene_split.py      DINOv2 scene clustering + scene-aware split (robustness analysis)
inspect_duplicates.py    contact sheets of duplicate / conflicting groups; duplicates in a random split
stats_compare.py         paired bootstrap and McNemar tests between models (per-image predictions)
similarity_check.py      accuracy vs. similarity to the nearest training image (DINOv2)
compare_splits.py        duplicate-aware vs. scene-aware split on the same held-out images
block_contribution.py    relative update and knock-out effect of each inserted attention block
gradcam.py               Grad-CAM for CNNs, Vim, DeiT and the hybrids
plot_acc_params.py       accuracy vs. parameter count figure
make_manifest.py         checksums of all images (data/manifest.csv)
rebuild_data.py          recreate the image folder from the original Kaggle downloads
setup_env.sh             Python venv + build of the Vim/Mamba CUDA kernels
patch_arch.py            build the kernels for the local GPU (Vim's setup.py hard-codes sm_53-sm_90)
patch_cuda13.py          two equivalent source substitutions needed to compile with CUDA 13
check_setup.py           sanity check: GPU, Vim checkpoint, hybrid wrapper = pretrained Vim
splits/                  split files used in the paper (file names and labels, no images)
results/                 summaries, metrics.json and per-image predictions of every run
data/manifest.csv        path, label, source, size, MD5 and pHash of every image
```

## Setup

Tested on Linux with an NVIDIA GB10 (compute capability 12.1), CUDA 13.0, PyTorch 2.11,
Python 3.12. Other recent NVIDIA GPUs and CUDA 12.x work as well.

```bash
git clone <this repository> && cd vim-attention-pv-soiling
CUDA_TAG=cu130 bash setup_env.sh            # cu124 etc. for other CUDA versions; 10-40 min (kernel build)
source .venv/bin/activate
mkdir -p checkpoints                        # Vim-Tiny ImageNet checkpoint (76.1% top-1):
#   download vim_t_midclstok_76p1acc.pth from https://huggingface.co/hustvl/Vim-tiny-midclstok
#   into checkpoints/
python check_setup.py --data-dir data/data2c   # must report max abs diff ~ 0
```

`setup_env.sh` clones the official Vim code (Apache-2.0) into `third_party/Vim` and compiles
its `causal-conv1d` and modified `mamba-1p1p1` for the local GPU. No root access is needed.

## Data

The paper uses two public collections of clean and dusty panel photographs:

| | Source | Licence | Clean | Dusty |
|---|---|---|---|---|
| D1 | [Solar Panel Dust Detection (Kaggle)](https://www.kaggle.com/datasets/hemanthsai7/solar-panel-dust-detection) | CC0 | 1502 files (1493 listed + 9 copies) | 1069 |
| D2 | [SolNet dataset (Kaggle upload)](https://www.kaggle.com/datasets/safwanshamsir99/solar-photovoltaics-panel-for-dust-detection), Onim et al., *Energies* 2023 | see source | 502 | 340 |

Download and unzip both, then rebuild the merged folder with the file names used in the split files:

```bash
python rebuild_data.py --sources ~/downloads/d1 ~/downloads/d2 --out data/data2c
```

Files are matched to `data/manifest.csv` by MD5 checksum; re-encoded files are matched by
perceptual hash. The result is `data/data2c/clean/` and `data/data2c/dusty/` (3413 images).

## Splits

`splits/splits_2class.csv` is the duplicate-aware split used for all main results:

```bash
python make_split.py --data-dir data/data2c --out splits/splits_2class.csv
```

Images are grouped when their 64-bit perceptual hashes differ in at most 4 bits; groups with
contradictory labels (14 groups, 37 images) are dropped; whole groups are assigned to
train/validation/test (70/15/15 per class, seed 42). Result: 2362 / 507 / 507 images.
`splits/splits_2class_duplicates.json` lists all duplicate and conflicting groups.

The scene-aware split of the robustness analysis (Section 4.5):

```bash
python make_scene_split.py --data-dir data/data2c --split-csv splits/splits_2class.csv \
    --threshold 0.90 --out splits/splits_2class_scene.csv
```

## Reproducing the paper

Common settings (bash):

```bash
D="DATA_DIR=data/data2c SPLIT_CSV=splits/splits_2class.csv"
X='--batch-size 32 --workers 8'
```

| Paper | What | Command |
|---|---|---|
| Table 1 | duplicate-aware split | `make_split.py` (above) |
| Table 4 | design screening, 1 seed, validation only | `env $D CONFIG=configs/screen.txt OUT_DIR=results/results_screen_2class SEEDS="0" EXTRA="$X --no-test" bash run_ablation.sh`, then the same with `configs/screen2.txt` |
| Table 6 (default recipe) | 3 seeds | `env $D CONFIG=configs/confirm.txt OUT_DIR=results/results_final_2class SEEDS="0 1 2" EXTRA="$X" bash run_ablation.sh` |
| Table 2 | common recipe, 5 seeds | `env $D CONFIG=configs/final_tuned.txt OUT_DIR=results/results_tuned_2class SEEDS="0 1 2 3 4" EXTRA="$X" bash run_ablation.sh`, then the same with `configs/small_cnn_tuned.txt` |
| Table 3 | paired bootstrap / McNemar | `python stats_compare.py --results results/results_tuned_2class --ref s12-2-12-2_t --split test` and `--split val+test` (pooled) |
| Figure 2 | accuracy vs. parameters | `python plot_acc_params.py --summary results/results_tuned_2class/summary.csv` |
| Table 5 | contribution of each attention block | `python block_contribution.py --data-dir data/data2c --runs "M12-A2-M12-A2=results/results_tuned_2class/s12-2-12-2_t" "M12-A4-M12=results/results_tuned_2class/m12-4-12_t" "M12-A4-M12 MLP=results/results_tuned_2class/m12-4-12_mlp_t"` (needs checkpoints) |
| Section 4.5 | similarity to nearest training image | `python similarity_check.py --data-dir data/data2c --split-csv splits/splits_2class.csv --results results/results_tuned_2class --split test` |
| Section 4.5 | scene-aware split, 5 seeds | `env DATA_DIR=data/data2c SPLIT_CSV=splits/splits_2class_scene.csv CONFIG=configs/scene_tuned.txt OUT_DIR=results/results_scene_2class SEEDS="0 1 2 3 4" EXTRA="$X" bash run_ablation.sh` |
| Section 4.5 | same images, both splits | `python compare_splits.py --split-a splits/splits_2class.csv --results-a results/results_tuned_2class --split-b splits/splits_2class_scene.csv --results-b results/results_scene_2class --emb splits/dinov2_embeddings.npz` |
| Figure 3 | Grad-CAM | `python gradcam.py --help` (needs checkpoints) |

Everything in the Table 3 row, Figure 2 and the similarity analysis runs from the included
predictions without retraining. Finished runs are skipped by `run_ablation.sh`, so delete or
rename a results folder to retrain it. The Mamba kernels are not bit-wise deterministic, so
retrained numbers can differ slightly from the included ones.

## Results (mean ± s.d. over five seeds, common training recipe)

Sorted by test accuracy. Models were compared and the hybrid configuration was selected on the
**validation** subset; the test subset was used once, for the final numbers.

| Model | Params (M) | Val accuracy (%) | Test accuracy (%) |
|---|---|---|---|
| ConvNeXt-Pico | 8.53 | 89.63 ± 1.18 | 91.99 ± 1.03 |
| ConvNeXt-Tiny | 27.82 | 90.77 ± 0.65 | 91.95 ± 1.40 |
| Vim + attention, M12-A4-M12 | 7.55 | 89.74 ± 0.86 | 90.22 ± 1.45 |
| **Vim + attention, M12-A2-M12-A2** (selected on validation) | 7.55 | **90.81 ± 0.69** | 89.86 ± 0.84 |
| ConvNeXt-Femto | 4.83 | 89.35 ± 1.51 | 89.70 ± 0.65 |
| DeiT-Tiny | 5.52 | 89.78 ± 0.77 | 89.43 ± 1.49 |
| Vim + attention, M12-A4-M12, MLP | 8.73 | 90.73 ± 0.91 | 89.07 ± 0.91 |
| Vim-Tiny | 6.96 | 89.94 ± 0.83 | 88.76 ± 0.61 |
| ResNet-18 | 11.18 | 86.59 ± 1.03 | 87.85 ± 1.17 |
| MobileNetV3-Large | 4.20 | 85.56 ± 1.69 | 84.89 ± 0.57 |

The Vim-attention hybrids with attention after layer 12 (M12-A2-M12-A2 and M12-A4-M12) do not
differ significantly (pooled validation and test: +0.36 points, p = 0.33). The finding is the
design rule (a few zero-initialised attention blocks in the middle of a pretrained Vim), not one
exact configuration.

See the paper for the full tables and statistical tests.

## Citation

See `CITATION.cff`. Please also cite Vision Mamba (Zhu et al., ICML 2024) and the dataset sources.

## Licence

Code: MIT (see `LICENSE`). Vim, cloned by `setup_env.sh`, is Apache-2.0. The images are not
part of this repository; their licences are those of the original datasets.
