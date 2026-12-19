#!/usr/bin/env bash
set -ex

echo "Building FlashAttention ${FLASH_ATTENTION_VERSION}"

git clone --depth=1 --branch=v${FLASH_ATTENTION_VERSION} https://github.com/Dao-AILab/flash-attention /opt/flash-attention ||
git clone --depth=1 https://github.com/Dao-AILab/flash-attention /opt/flash-attention

cd /opt/flash-attention

# Generate the diff dynamically
python3 /tmp/flash-attention/generate_diff.py
git apply /tmp/flash-attention/patch.diff
git diff
git status

# Forcefully override architecture list in setup.py

# Forcefully override architecture list and CUDA_ARCHITECTURES in setup.py

# The headers of PyTorch 2.15+ need C++20
if python3 -c 'import sys, torch; sys.exit(tuple(map(int, torch.__version__.split(".")[:2])) < (2, 15))'; then
    sed -i 's/-std=c++17/-std=c++20/g' setup.py
    grep -n 'std=c++' setup.py
fi

# Fix the package version
codebase_version=$(grep -E '^__version__\s*=\s*"' flash_attn/__init__.py | sed -E 's/^__version__\s*=\s*"([^"]+)".*/\1/')
echo "Codebase version: ${codebase_version}"
echo "Wanted version: ${FLASH_ATTENTION_VERSION}"

if [ "$codebase_version" != "${FLASH_ATTENTION_VERSION}" ]; then
    sed -i \
        -e "s|^__version__ = \".*\"|__version__ = \"${FLASH_ATTENTION_VERSION}\"|" \
        flash_attn/__init__.py
    cat flash_attn/__init__.py
fi

# export MAX_JOBS="$(nproc)" this breaks with actual flash-attention
#if [[ -z "${IS_SBSA}" || "${IS_SBSA}" == "0" || "${IS_SBSA,,}" == "false" ]]; then
#    export MAX_JOBS=6
    # Limit build to the current CUDA SM's from device
#    export FLASH_ATTN_CUDA_ARCHS=$CUDA_ARCH_LIST
#else
#    export MAX_JOBS="6"
#fi

export MAX_JOBS="6"
export FLASH_ATTN_CUDA_ARCHS="87"
export TORCH_CUDA_ARCH_LIST="8.7"
export NVCC_THREADS=1
export CMAKE_BUILD_PARALLEL_LEVEL=$MAX_JOBS
echo "Building with MAX_JOBS=$MAX_JOBS and CMAKE_BUILD_PARALLEL_LEVEL=$CMAKE_BUILD_PARALLEL_LEVEL"

# https://github.com/Dao-AILab/flash-attention/blob/dc742f2c47baa4b15cc33e6a2444f33d02c0a6d4/setup.py#L59-L66
# We cannot compare the `1` to `TRUE` here as -----> [ "1" = "TRUE" ] && echo "Equal" || echo "Not equal"
MAX_JOBS=$MAX_JOBS \
FLASH_ATTN_CUDA_ARCHS="87" \
TORCH_CUDA_ARCH_LIST="8.7" \
CUDA_ARCHITECTURES="87" \
CMAKE_BUILD_PARALLEL_LEVEL=$MAX_JOBS \
FLASH_ATTENTION_FORCE_BUILD="TRUE" \
FLASH_ATTENTION_FORCE_CXX11_ABI="FALSE" \
FLASH_ATTENTION_SKIP_CUDA_BUILD="FALSE" \
uv build --wheel . -v --no-build-isolation --out-dir /opt/flash-attention/wheels/

ls /opt
cd /

uv pip install /opt/flash-attention/wheels/flash_attn-*.whl
#pip3 show flash-attn && python3 -c 'import flash_attn'

# FlashAttention4 (cute) is a CuTe DSL implementation for Hopper/Blackwell (sm90+). It pins
# nvidia-cutlass-dsl==4.1.0 (which needs cuda-python<13), so only build it when a target
# arch can use it; sm_87 uses the FlashAttention 2 kernels above.
if tr ';, ' '\n\n\n' <<< "${CUDAARCHS}" | grep -qE '^(9[0-9]|[1-9][0-9]{2})'; then
    echo "Building FlashAttention4 (cute) ${FLASH_ATTENTION_VERSION}"
    cd /opt/flash-attention/flash_attn/cute
    uv build --wheel . -v --no-build-isolation --out-dir /opt/flash-attention/wheels
    uv pip install /opt/flash-attention/wheels/flash_attn_*.whl || echo "Failed to install FlashAttention4(a CuTeDSL-based implementation for Hopper and Blackwell GPUs)"
else
    echo "Skipping FlashAttention4 (cute): no sm90+ target in CUDAARCHS=${CUDAARCHS}"
fi

twine upload --verbose /opt/flash-attention/wheels/flash_attn*.whl || echo "failed to upload wheel to ${TWINE_REPOSITORY_URL}"
