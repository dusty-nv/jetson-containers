#!/usr/bin/env bash
# The sglang-kernel wheels on PyPI only contain SM90+ code: they import fine on
# Orin (sm_87) and then fail on the first kernel call, so always build from source.
set -ex

: "${SGL_KERNEL_VERSION:?}" "${SGLANG_REF:?}" "${SGL_KERNEL_CUDA_ARCHS:?}" "${PIP_WHEEL_DIR:?}"

# not /opt/sglang: the sglang package makes its own checkout there
SRC=/tmp/sgl-kernel/src
git init -q $SRC
cd $SRC
git fetch -q --depth 1 https://github.com/sgl-project/sglang "${SGLANG_REF}"
git checkout -q FETCH_HEAD
cd python/sglang/kernels/aot

if [ "$(sed -n 's/^version = "\(.*\)"/\1/p' pyproject.toml)" != "${SGL_KERNEL_VERSION}" ]; then
	echo "SGLang ${SGLANG_REF} doesn't provide sglang-kernel ${SGL_KERNEL_VERSION}, update packages/llm/sglang/version.py"
	exit 1
fi

if [ "${SGL_KERNEL_CUDA_ARCHS}" = "87" ]; then
	# Only generate sm_87 code, instead of sm_80 to sm_121 on top of it
	sed -i -E '/INFLLM_FLASH_CUDA_FLAGS/ s/compute_80,code=sm_80/compute_87,code=sm_87/' CMakeLists.txt
	sed -i -E '/-gencode=arch=compute_/{/sm_87/!d}' CMakeLists.txt
	grep -n 'gencode=' CMakeLists.txt
fi

uv pip install scikit-build-core ninja wheel 'cmake<4'

export CMAKE_BUILD_PARALLEL_LEVEL=8
uv build --wheel --no-build-isolation . --out-dir "${PIP_WHEEL_DIR}" \
	-Ccmake.define.ENABLE_BELOW_SM90=ON \
	-Ccmake.define.CUDA_VERSION="${CUDA_VERSION}" \
	-Ccmake.define.SGL_KERNEL_COMPILE_THREADS=1

uv pip install --no-deps "${PIP_WHEEL_DIR}"/sglang_kernel-*.whl
cd /
rm -rf $SRC

python3 -c 'import sgl_kernel; print("sgl-kernel", sgl_kernel.__version__)'

twine upload --verbose "${PIP_WHEEL_DIR}"/sglang_kernel-*.whl || echo "failed to upload wheel to ${TWINE_REPOSITORY_URL}"
