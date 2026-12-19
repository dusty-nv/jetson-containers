#!/usr/bin/env bash
set -ex
echo "Building torchvision ${TORCHVISION_VERSION}"

# Build the C++ TorchVision library and headers for the PyTorch;
# the installed Python package only ships the torchvision/_C.so module.
TORCH_DIR="$(python3 -c 'import os, torch; print(os.path.dirname(torch.__file__))')"

REPO_DIR="/tmp/vision"
INSTALL_DIR="${TORCHVISION_DIR}"
BRANCH_VERSION=$(echo "$TORCHVISION_VERSION" | sed 's/^\([0-9]*\.[0-9]*\)\.0$/\1/')
git clone --branch=v${TORCHVISION_VERSION} --recursive --depth=1 https://github.com/pytorch/vision $REPO_DIR ||
git clone --branch=release/${BRANCH_VERSION} --recursive --depth=1 https://github.com/pytorch/vision $REPO_DIR ||
git clone --recursive --depth=1 https://github.com/pytorch/vision $REPO_DIR
cd $REPO_DIR

# Build the Python wheel library for TorchVision
BUILD_VERSION=${TORCHVISION_VERSION} python3 setup.py --verbose bdist_wheel --dist-dir /opt

# Install the Python wheel library for TorchVision
uv pip install /opt/torchvision*.whl
uv pip show torchvision && python3 -c 'import torchvision; print(torchvision.__version__);'

# Upload the Python wheel library for TorchVision to the local PyPI server
twine upload --verbose /opt/torchvision*.whl || echo "failed to upload wheel to ${TWINE_REPOSITORY_URL}"

# Build the C++ TorchVision library and headers for the PyTorch
cmake -S "${REPO_DIR}" -B "${REPO_DIR}/build" \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_PREFIX_PATH="${TORCH_DIR}" \
      -DCMAKE_INSTALL_PREFIX="${INSTALL_DIR}" \
      -DWITH_CUDA=ON \
      -DTORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST}"
cmake --build "${REPO_DIR}/build" -j"$(nproc)"
cmake --install "${REPO_DIR}/build"
ls "${INSTALL_DIR}/lib/libtorchvision.so" "${INSTALL_DIR}/include/torchvision/vision.h"

# Upload the C++ TorchVision library and headers for the PyTorch to the local PyPI server
tarpack upload "torchvision-${TORCHVISION_VERSION}" "${INSTALL_DIR}"  || echo "failed to upload tarball"

# Cleanup
cd ../
rm -rf "${REPO_DIR}"
