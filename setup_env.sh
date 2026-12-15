#!/usr/bin/env bash
# One-time environment setup on a Linux machine with an NVIDIA GPU (no root needed).
#
# Requirements:
#   - NVIDIA driver                      (check: nvidia-smi)
#   - CUDA toolkit with nvcc, SAME MAJOR VERSION as the PyTorch wheel (check: nvcc --version)
#   - Python 3.10-3.12 with the venv module
#
# The Mamba kernels (causal-conv1d and Vim's modified mamba-1p1p1) are COMPILED here, which
# takes 10-40 minutes. Vim needs its OWN mamba-1p1p1 (bidirectional "v2"), not mamba_ssm from PyPI.
#
# Usage:
#   CUDA_TAG=cu130 bash setup_env.sh          # paper setup: CUDA 13.0, PyTorch 2.11
#   CUDA_TAG=cu124 bash setup_env.sh          # e.g. CUDA 12.4
#   source .venv/bin/activate                 # in every new shell afterwards
set -euo pipefail

VENV=${VENV:-.venv}
PY=${PY:-python3}
CUDA_TAG=${CUDA_TAG:-cu130}
TORCH_SPEC=${TORCH_SPEC:-}            # e.g. TORCH_SPEC="torch==2.11.*" to pin the paper version
VIM_REPO=${VIM_REPO:-third_party/Vim}

[ -d "$VENV" ] || "$PY" -m venv "$VENV"
# shellcheck disable=SC1091
source "$VENV/bin/activate"

pip install --upgrade pip wheel setuptools
pip install ${TORCH_SPEC:-torch} torchvision --index-url "https://download.pytorch.org/whl/$CUDA_TAG"
pip install -r requirements.txt

python - <<'EOF'
import torch
print("torch", torch.__version__, "cuda", torch.version.cuda, "gpu available:", torch.cuda.is_available())
assert torch.cuda.is_available(), "PyTorch cannot see the GPU - check the driver and CUDA_TAG"
EOF
nvcc --version || { echo "nvcc not found: install or load the CUDA toolkit"; exit 1; }

# Official Vim code (model definition, rope.py, modified mamba and causal-conv1d)
[ -d "$VIM_REPO" ] || git clone https://github.com/hustvl/Vim.git "$VIM_REPO"
MAMBA_SRC=${MAMBA_SRC:-$VIM_REPO/mamba-1p1p1}
CAUSAL_SRC=${CAUSAL_SRC:-$VIM_REPO/causal-conv1d}

export CAUSAL_CONV1D_FORCE_BUILD=TRUE MAMBA_FORCE_BUILD=TRUE
export MAX_JOBS=${MAX_JOBS:-8}
# Build only for this GPU's architecture, e.g. "8.0" A100, "8.9" RTX 4090, "9.0" H100, "12.1" GB10
if [ -z "${TORCH_CUDA_ARCH_LIST:-}" ]; then
  export TORCH_CUDA_ARCH_LIST=$(python -c "import torch;m,n=torch.cuda.get_device_capability();print(f'{m}.{n}')")
fi
echo "building kernels for arch $TORCH_CUDA_ARCH_LIST"

# Vim's setup.py files hard-code sm_53..sm_90; build for this GPU instead (needed for newer GPUs)
python patch_arch.py "$CAUSAL_SRC/setup.py" "$MAMBA_SRC/setup.py"
# CUDA 13 (CUB 3) removed cub::LaneId / cub::CTA_SYNC used by Vim's mamba kernels.
# The replacements are equivalent; the patch is harmless on older CUDA versions.
python patch_cuda13.py "$MAMBA_SRC"
pip install --no-build-isolation -e "$CAUSAL_SRC"
pip install --no-build-isolation -e "$MAMBA_SRC"

python - <<'EOF'
import inspect, mamba_ssm
from mamba_ssm.modules.mamba_simple import Mamba
assert "bimamba_type" in inspect.signature(Mamba.__init__).parameters, \
    "this mamba_ssm is the PyPI version - install Vim's mamba-1p1p1 instead"
print("mamba_ssm", mamba_ssm.__version__, "(Vim bidirectional version) OK")
EOF
echo "Environment ready.  Next:  source $VENV/bin/activate && python check_setup.py --data-dir data/data2c"
