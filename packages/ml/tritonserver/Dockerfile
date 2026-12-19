#---
# name: tritonserver
# group: ml
# config: config.py
# requires: '>=32.6'
# depends: [cuda, cudastack:standard, python]
# buildkit_device: nvidia.com/gpu=all
# test: test.py
# notes: https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/jetson.html
#---
ARG BASE_IMAGE
FROM ${BASE_IMAGE}

ARG CUDA_ARCHITECTURES \
  TRITON_URL \
  TRITON_TAR \
  TRITON_VERSION \
  TRITON_CLIENTS \
  TRITON_REPO_DIR="/tmp/server" \
  TRITON_BUILD_DIR="/tmp/server/build" \
  TRITON_INSTALL_DIR="/opt/tritonserver" \
  TRITON_REPO="https://github.com/triton-inference-server/server.git" \
  FORCE_BUILD=off

COPY --chmod=0755 install.sh build.sh /tmp/tritonserver/
RUN (/tmp/tritonserver/install.sh || /tmp/tritonserver/build.sh) && rm -rf /tmp/tritonserver

ENV PATH="${TRITON_INSTALL_DIR}/bin:${PATH}"
ENV LD_LIBRARY_PATH="$LD_LIBRARY_PATH:/usr/local/cuda/targets/aarch64-linux/lib"
