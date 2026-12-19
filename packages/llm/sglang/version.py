# shared by sglang and sgl-kernel, which are built from the same SGLang checkout
import os

# SGLang main as of 2026-12-17 (Qwen4MoeConfig isn't in v1.0.0). Set SGLANG_REF to build another
# commit/branch/tag: SGL_KERNEL_VERSION and the versions pinned in config.py must then match
# the ones in its python/pyproject.toml.
SGLANG_REF = os.environ.get('SGLANG_REF') or 'c7c5f214ae039c762a9b3217ba63f2d27abaef25'
SGL_KERNEL_VERSION = '0.4.12'
