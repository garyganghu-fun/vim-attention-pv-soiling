"""Fix Vim's mamba-1p1p1 kernel source for CUDA 13 (CCCL/CUB 3.x).

CUB 3 removed cub::LaneId() and cub::CTA_SYNC(), which reverse_scan.cuh still uses:
  cub::CTA_SYNC()  -> __syncthreads()          (identical behaviour)
  cub::LaneId()    -> PTX %laneid read          (identical to what cub::LaneId did)

Usage:
    python patch_cuda13.py third_party/Vim/mamba-1p1p1
A backup reverse_scan.cuh.orig is kept.
"""
import os
import shutil
import sys

root = sys.argv[1] if len(sys.argv) > 1 else "third_party/Vim/mamba-1p1p1"
path = os.path.join(root, "csrc", "selective_scan", "reverse_scan.cuh")
src = open(path).read()
if "vim_compat_lane_id" in src:
    print(f"{path}: already patched")
    sys.exit(0)

anchor = '#include "uninitialized_copy.cuh"\n'
assert anchor in src, "include anchor not found - the Vim source differs from the version this patch was written for"
shim = anchor + '''
// --- patched by patch_cuda13.py: cub::LaneId / cub::CTA_SYNC were removed in CUB 3 (CUDA 13)
__device__ __forceinline__ unsigned int vim_compat_lane_id() {
    unsigned int ret;
    asm volatile("mov.u32 %0, %%laneid;" : "=r"(ret));
    return ret;
}
'''
new = src.replace(anchor, shim, 1)
n_lane = new.count("cub::LaneId()")
n_sync = new.count("cub::CTA_SYNC()")
new = new.replace("cub::LaneId()", "vim_compat_lane_id()").replace("cub::CTA_SYNC()", "__syncthreads()")
shutil.copy(path, path + ".orig")
open(path, "w").write(new)
print(f"{path}: patched (LaneId x{n_lane}, CTA_SYNC x{n_sync})")
