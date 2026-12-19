#!/usr/bin/env python3
"""Fail the build if a dependency silently replaced a package compiled for this GPU."""
import glob
import os
import subprocess
from importlib.metadata import PackageNotFoundError, requires, version

import torch
from packaging.requirements import Requirement

errors = []

for name in ('torch', 'torchvision', 'torchaudio', 'transformers', 'sglang-kernel', 'flashinfer-python'):
    print(f'{name:20} {version(name)}')

for req in map(Requirement, requires('sglang')):
    if req.marker and not req.marker.evaluate({'extra': ''}):
        continue
    try:
        if not req.specifier.contains(version(req.name), prereleases=True):
            errors.append(f'sglang requires {req}, found {version(req.name)}')
    except PackageNotFoundError:
        errors.append(f'sglang requires {req}, which is not installed')

arch = os.environ['CUDA_ARCHITECTURES'].split(';')[0].split(',')[0].split()[0]  # 87 on Orin
import flashinfer_jit_cache
if version('flashinfer-jit-cache') != version('flashinfer-python'):
    errors.append('flashinfer-jit-cache and flashinfer-python versions differ')

import sgl_kernel
for lib in glob.glob(f'{os.path.dirname(sgl_kernel.__file__)}/sm100/common_ops*.so'):
    elfs = subprocess.run(['cuobjdump', '--list-elf', lib], capture_output=True, text=True).stdout
    if f'sm_{arch}' not in elfs:
        errors.append(f'{lib} has no sm_{arch} code')

if int(arch) < 90:
    # needed by the Qwen4 sparse attention decode, only reported missing at the first request
    from flash_attn import flash_attn_varlen_func
    print(f"flash-attn           {version('flash-attn')}")

import sglang
from sglang.srt.models.qwen4_exp import Qwen4ExpForConditionalGeneration
print(f'sglang               {sglang.__version__} ({sglang.__file__})')

if errors:
    raise SystemExit('\n'.join(['Broken SGLang install:'] + errors))
print('SGLang install OK')
