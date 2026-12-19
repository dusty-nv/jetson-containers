#---
# name: sglang
# group: llm
# config: config.py
# depends: [sgl-kernel, torch-memory-saver]
# buildkit_device: nvidia.com/gpu=all
# requires: '>=36'
# test: test.py
# notes: https://github.com/sgl-project/sglang
#---
ARG BASE_IMAGE
FROM ${BASE_IMAGE}

ARG SGLANG_VERSION \
    SGLANG_VERSION_SPEC \
    SGLANG_REF \
    IS_SBSA \
    FORCE_BUILD=off \
    TMP=/tmp/sglang

RUN apt-get update -y && \
    apt-get install -y --no-install-recommends \
        libnuma-dev \
        libsndfile1 \
        libsndfile1-dev \
        libprotobuf-dev \
        libsm6 \
        ffmpeg \
        libavutil-dev \
        libavcodec-dev \
        libavformat-dev \
        libavdevice-dev \
        libxext6 \
        libgl1 && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/*

COPY build.sh install.sh check.py $TMP/
COPY patches $TMP/patches
RUN $TMP/install.sh || $TMP/build.sh || touch $TMP/.build.failed

# this retains the stage above for debugging on build failure
RUN if [ -f $TMP/.build.failed ]; then \
      echo "SGLANG ${SGLANG_VERSION} build failed!"; \
      exit 1; \
    fi

# SGLang pins transformers itself, only check that nothing replaced what was compiled for this GPU
RUN python3 $TMP/check.py
