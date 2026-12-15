"""Make Vim's bundled causal-conv1d and mamba-1p1p1 build for YOUR GPU.

Their setup.py files hard-code GPU targets sm_53 ... sm_90. CUDA 13 no longer supports
sm_53/62/70/72 (so nvcc fails), and the list does not include newer GPUs such as
Blackwell (sm_100/sm_120/sm_121), so the kernels would not run on them.
This script replaces that list with the architectures in TORCH_CUDA_ARCH_LIST
(e.g. "12.1", or "8.0;9.0").

Usage:
    export TORCH_CUDA_ARCH_LIST=12.1
    python patch_arch.py third_party/Vim/causal-conv1d/setup.py third_party/Vim/mamba-1p1p1/setup.py
A backup setup.py.orig is kept next to each file.
"""
import os
import re
import shutil
import sys

NEW_BLOCK = '''{indent}# patched by patch_arch.py: build only for TORCH_CUDA_ARCH_LIST
{indent}for _arch in os.environ.get("TORCH_CUDA_ARCH_LIST", "8.0").replace(" ", ";").split(";"):
{indent}    _arch = _arch.replace("+PTX", "").strip()
{indent}    if _arch:
{indent}        _a = _arch.replace(".", "")
{indent}        cc_flag.append("-gencode")
{indent}        cc_flag.append(f"arch=compute_{{_a}},code=sm_{{_a}}")
'''

# from the first hard-coded sm_53 gencode through the (optional) sm_90 block
PATTERN = re.compile(
    r'(?P<indent>[ \t]*)cc_flag\.append\("-gencode"\)\n[ \t]*cc_flag\.append\("arch=compute_53,code=sm_53"\)\n'
    r'(?:.*\n)*?'
    r'[ \t]*cc_flag\.append\("arch=compute_90,code=sm_90"\)\n'
)

for path in sys.argv[1:]:
    src = open(path).read()
    if "patched by patch_arch.py" in src:
        print(f"{path}: already patched")
        continue
    new, n = PATTERN.subn(lambda m: NEW_BLOCK.format(indent=m.group("indent")), src)
    if n == 0:
        print(f"{path}: hard-coded arch block NOT found - check the -gencode lines in this setup.py by hand")
        continue
    if "\nimport os" not in new and not new.startswith("import os"):
        new = "import os\n" + new
    shutil.copy(path, path + ".orig")
    open(path, "w").write(new)
    print(f"{path}: patched ({n} block) -> archs {os.environ.get('TORCH_CUDA_ARCH_LIST', '8.0')}")
