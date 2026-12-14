#!/usr/bin/env bash
set -ex

uv pip install \
  compressed-tensors \
  datasets \
  decord2 \
  fastapi \
  hf_transfer \
  huggingface_hub \
  interegular \
  "llguidance>=0.7.11,<0.8.0" \
  modelscope \
  ninja \
  orjson \
  packaging \
  partial_json_parser \
  pillow \
  "prometheus-client>=0.20.0" \
  psutil \
  pydantic \
  nvidia-ml-py \
  python-multipart \
  "pyzmq>=25.1.2" \
  "soundfile>=0.13.1" \
  "torchao>=0.9.0" \
  uvicorn \
  uvloop \
  "blobfile>=3.0.0" \
  "anthropic" \
  "msgspec" \
  orjson \
  litellm \
  pybase64 \
  fastapi \
  outlines

if [ "$FORCE_BUILD" == "on" ]; then
	echo "Forcing build of sglang ${SGLANG_VERSION}"
	exit 1
fi

# Clone and build sgl-kernel from source for Jetson AGX Orin (sm_87)
git clone https://github.com/sgl-project/sgl-kernel.git /opt/sgl-kernel
cd /opt/sgl-kernel
export TORCH_CUDA_ARCH_LIST="8.7"
export FLASH_ATTN_CUDA_ARCHS="87"
export MAX_JOBS=10
python3 -m pip install --no-build-isolation .
cd /
#uv pip install sgl-kernel "sglang[all]~=${SGLANG_VERSION}" || \
#uv pip install sgl-kernel "sglang[all]~=${SGLANG_VERSION_SPEC}"
