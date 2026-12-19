#!/usr/bin/env bash
set -ex

# JetPack 7+ has no Jetson release tarball (config.py leaves TRITON_URL empty):
# exit non-zero so the Dockerfile falls back to build.sh.
if [ "$FORCE_BUILD" == "on" ] || [ -z "${TRITON_URL}" ]; then
  echo "Building Triton Server ${TRITON_VERSION} from source"
  exit 1
fi

cd /opt && \
    wget $WGET_FLAGS ${TRITON_URL} -O ${TRITON_TAR} && \
    tar -xzvf ${TRITON_TAR} && \
    rm ${TRITON_TAR}

uv pip install --upgrade /opt/${TRITON_CLIENTS}/python/tritonclient-${TRITON_VERSION}-py3-none-manylinux2014_aarch64.whl[all]

apt-get update && \
    apt-get install -y --no-install-recommends \
    libb64-0d \
    libre2-9 \
    libssl3 \
    rapidjson-dev \
    libopenblas-dev \
    libarchive-dev \
    zlib1g \
    curl \
    jq \
    python3-scipy \
    python3-pip \
    && rm -rf /var/lib/apt/lists/* \
    && apt-get clean

python3 -m pip install --no-cache-dir --upgrade pip setuptools && \
    python3 -m pip install --no-cache-dir \
    "numba<0.57" \
    "librosa" \
    "grpcio-tools" \
    "attrdict" \
    "pillow"

uv pip install $(find /usr -name "tensorrt-*-cp310-*-linux_aarch64.whl" -print -quit)
