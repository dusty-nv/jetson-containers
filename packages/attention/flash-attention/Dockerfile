#---
# name: flash-attention
# group: attention
# config: config.py
# depends: [pytorch, triton, cutlass]
# buildkit_device: nvidia.com/gpu=all
# requires: '>=35'
# test: test.py
#---
ARG BASE_IMAGE
FROM ${BASE_IMAGE}

ARG FLASH_ATTENTION_VERSION \
    IS_SBSA \
    CUDA_ARCHITECTURES \
    FORCE_BUILD=off

ENV TORCH_CUDA_ARCH_LIST="8.7" \
    FLASH_ATTN_CUDA_ARCHS="87"

COPY build.sh install.sh patches /tmp/flash-attention/

RUN /tmp/flash-attention/install.sh || /tmp/flash-attention/build.sh

