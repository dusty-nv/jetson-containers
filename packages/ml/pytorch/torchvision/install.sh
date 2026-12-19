#!/usr/bin/env bash
set -ex

if [ "$FORCE_BUILD" == "on" ]; then
	echo "Forcing build of torchvision ${TORCHVISION_VERSION}"
	exit 1
fi

uv pip install torchvision~=${TORCHVISION_VERSION} || \
uv pip install --prerelease=allow "torchvision>=${TORCHVISION_VERSION}.dev,<=${TORCHVISION_VERSION}"

# The C++ library (libtorchvision.so) is optional: a version without a tarball
# keeps the wheel instead of rebuilding everything in build.sh.
mkdir -p "${TORCHVISION_DIR}"
TARPACK_PREFIX="${TORCHVISION_DIR}" tarpack install "torchvision-${TORCHVISION_VERSION}" || \
  echo "WARNING: no C++ TorchVision tarball for ${TORCHVISION_VERSION}; only the Python package is installed"

if [ "$(lsb_release -rs)" = "20.04" ]; then
    # https://github.com/conda/conda/issues/13619
    uv pip install pyopenssl==24.0.0
fi
