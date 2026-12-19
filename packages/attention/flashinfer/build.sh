#!/usr/bin/env bash
set -ex

echo "Building FlashInfer ${FLASHINFER_VERSION}"

REPO_URL="https://github.com/flashinfer-ai/flashinfer"
REPO_DIR="/opt/flashinfer"

git clone --recursive --depth=1 --branch=v${FLASHINFER_VERSION} $REPO_URL $REPO_DIR ||
git clone --recursive --depth=1 $REPO_URL $REPO_DIR

cd $REPO_DIR
VERSION_FILE="version.txt"
if [[ ! -f "$VERSION_FILE" ]]; then
  echo "¡Error! Not exists $VERSION_FILE" >&2
  exit 1
fi
sed -i "1,\$c\\${FLASHINFER_VERSION}" version.txt
# Detect CUDA major version
CUDA_VER=$(/usr/local/cuda/bin/nvcc --version | grep "release" | sed -E 's/.*release ([0-9]+)\..*/\1/')
echo "Detected CUDA version: $CUDA_VER"

# Choose NVSHMEM package name based on CUDA version
if [[ "$CUDA_VER" -ge 13 ]]; then
    NVSHMEM_PKG="nvidia-nvshmem-cu13"
elif [[ "$CUDA_VER" -ge 12 ]]; then
    NVSHMEM_PKG="nvidia-nvshmem-cu12"
else
    echo "Unsupported CUDA version: $CUDA_VER" >&2
    exit 1
fi
echo "Using NVSHMEM package: $NVSHMEM_PKG"

uv pip install --no-cache build setuptools wheel ninja mpi4py nvidia-ml-py einops $NVSHMEM_PKG requests tqdm

export CUDA_HOME=/usr/local/cuda
export LD_LIBRARY_PATH=${CUDA_HOME}/lib64/stubs:${LD_LIBRARY_PATH}
export LIBRARY_PATH=${CUDA_HOME}/lib64/stubs:${LIBRARY_PATH}
if [[ "${TORCH_CUDA_ARCH_LIST}" == "8.7" ]]; then
    export FLASHINFER_CUDA_ARCH_LIST="8.7"
    uv pip install cuda-python==13.2.0 --default-index https://pypi.org/simple/
    # Orin: CuTe DSL (nvidia-cutlass-dsl) is Blackwell-only; drop it from the wheel's
    # dependencies (pyproject reads requirements.txt) so consumers don't inherit the pin.
    sed -i '/^nvidia-cutlass-dsl/d' requirements.txt
else
  export FLASHINFER_CUDA_ARCH_LIST="8.7 9.0a 10.0a 10.3a 11.0f 12.0f"
fi

# the optional multi-node MoE backend (NIXL-EP) isn't used on Jetson
export BUILD_NVEP=0

uv pip install -r requirements.txt --prerelease=allow
cd /opt/flashinfer/
uv build --no-build-isolation -v --wheel . --out-dir /opt/wheels/ || echo "failed to build flashinfer wheel"
if [ -d /opt/flashinfer/flashinfer-jit-cache-provider ]; then
  # FlashInfer >= 0.7: the AOT kernels live in one provider wheel per GPU architecture and
  # flashinfer-jit-cache is only a shim depending on them. No published provider covers sm87.
  # The prebuilt cubins are skipped: they're SM90+ only and get downloaded on demand.
  for arch in ${FLASHINFER_CUDA_ARCH_LIST}; do
    cd /opt/flashinfer/flashinfer-jit-cache-provider
    rm -rf build flashinfer_jit_cache_provider/jit_cache
    FLASHINFER_JIT_CACHE_PROVIDER_ARCH="${arch}" \
    uv build --no-build-isolation -v --wheel . --out-dir /opt/wheels/
  done
  cd /opt/flashinfer/flashinfer-jit-cache
  FLASHINFER_JIT_CACHE_PROVIDER_ARCHS="${FLASHINFER_CUDA_ARCH_LIST}" \
  uv build --no-build-isolation -v --wheel . --out-dir /opt/wheels/
else
cd /opt/flashinfer/flashinfer-cubin
uv build --no-build-isolation -v --wheel . --out-dir /opt/wheels/ || echo "failed to build flashinfer-cubin wheel"
# gen_all_modules() calls gen_bgmv_moe_module() unconditionally, but that kernel only supports
# SM90+, so the AOT jit-cache build aborts for Orin (sm87). Only add it when an SM90+ arch is built.
sed -i -E 's/^( *)jit_specs\.append\(gen_bgmv_moe_module\(\)\)$/\1if any(v for k, v in sm_capabilities.items() if k.startswith(("sm9", "sm1"))):\n\1    jit_specs.append(gen_bgmv_moe_module())/' /opt/flashinfer/flashinfer/aot.py
cd /opt/flashinfer/flashinfer-jit-cache
uv build --no-build-isolation -v --wheel . --out-dir /opt/wheels/ || echo "failed to build flashinfer-jit-cache wheel"
fi
# Install AOT wheel
uv pip install /opt/wheels/flashinfer*.whl

twine upload --verbose /opt/wheels/flashinfer*.whl || echo "failed to upload wheel to ${TWINE_REPOSITORY_URL}"
