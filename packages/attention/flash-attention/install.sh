#!/usr/bin/env bash
set -ex

export FLASH_ATTN_CUDA_ARCHS="87"
export TORCH_CUDA_ARCH_LIST="8.7"

if [ "$FORCE_BUILD" == "on" ]; then
	echo "Forcing build of FlashAttention ${FLASH_ATTENTION_VERSION}"
	exit 1
fi

export FLASH_ATTN_CUDA_ARCHS="87"
export TORCH_CUDA_ARCH_LIST="8.7"

# Patch setup.py default string if it overrides env variables
python3 -c '
with open("setup.py", "r") as f:
    content = f.read()
content = content.replace("\"80;90;100;110;120\"", "\"87\"")
content = content.replace("\"80;90;100;120\"", "\"87\"")
with open("setup.py", "w") as f:
    f.write(content)
'
uv pip install flash-attn==${FLASH_ATTENTION_VERSION}
uv pip show flash-attn && python3 -c 'import flash_attn'
