#---
# name: sgl-kernel
# group: sglang
# config: config.py
# depends: [cuda, cmake, pytorch, ninja]
# buildkit_device: nvidia.com/gpu=all
# requires: '>=36'
# test: test.py
# notes: https://github.com/sgl-project/sglang/tree/main/python/sglang/kernels/aot
#---
ARG BASE_IMAGE
FROM ${BASE_IMAGE}

ARG SGL_KERNEL_VERSION \
    SGL_KERNEL_CUDA_ARCHS \
    SGLANG_REF \
    CUDA_VERSION \
    TMP=/tmp/sgl-kernel

# Fixes docker build error "failed to create NVIDIA Container Runtime: requirements not met:
# unsatisfied condition: cuda>=12.9 (cuda=12.6): unknown"
# Due to Jetson having a different GPU architecture and NVML isn't fully supported.
# Disables the CUDA version check and version enforcement by the container runtime
ENV NVIDIA_REQUIRE_CUDA=""
ENV NVIDIA_DISABLE_REQUIRE="true"

COPY build.sh $TMP/
RUN $TMP/build.sh
