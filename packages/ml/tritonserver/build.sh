#!/usr/bin/env bash
set -ex

# =============================================================================
# Configuration
# =============================================================================
# The Dockerfile passes these as ARGs. The defaults repeat them so the script
# also runs by hand in a container started from the bedrock image.
TRITON_REPO=${TRITON_REPO:-https://github.com/triton-inference-server/server.git}
TRITON_REPO_DIR=${TRITON_REPO_DIR:-/tmp/server}
TRITON_BUILD_DIR=${TRITON_BUILD_DIR:-${TRITON_REPO_DIR}/build}
TRITON_INSTALL_DIR=${TRITON_INSTALL_DIR:-/opt/tritonserver}
# build.py defaults to 2x the CPU count, which runs out of memory on the Orin
# when several heavy C++ units compile at once.
BUILD_PARALLEL=${BUILD_PARALLEL:-$(nproc)}

echo "Building Triton Server ${TRITON_VERSION}"

# =============================================================================
# Build dependencies
# =============================================================================
# Subset of Triton's own Ubuntu build base (build.py, create_dockerfile_buildbase)
# that the bedrock image does not ship:
# - rapidjson, b64, re2, ssl, curl, archive, zlib, numa, uuid: libraries the
#   core links against (JSON, HTTP/gRPC, model repository, CPU affinity).
# - libboost-dev: header-only Boost used by the Python backend (shared memory).
# - patchelf: rewrites the rpath of the libraries copied into backends/.
# - pkg-config, autoconf, automake, libtool, build-essential: tools of the
#   third-party libraries (gRPC, protobuf, curl) that the core builds from source.
apt-get update
apt-get install -y --no-install-recommends \
        rapidjson-dev \
        libb64-dev \
        libre2-dev \
        libssl-dev \
        libboost-dev \
        libarchive-dev \
        zlib1g-dev \
        libnuma-dev \
        libcurl4-openssl-dev \
        uuid-dev \
        patchelf \
        pkg-config \
        autoconf \
        automake \
        libtool \
        build-essential
rm -rf /var/lib/apt/lists/*
apt-get clean

# =============================================================================
# GPU targets
# =============================================================================
# The Triton backend utilities read their targets from CUDA_ARCH_LIST; without
# it they build for 75/80/86/89/90/100/120 and skip Orin (87). Keep the value
# the environment already has and fall back to CUDA_ARCHITECTURES (e.g. "87"),
# which the cuda package exports into every image.
CUDA_ARCH_LIST="${CUDA_ARCH_LIST:-${CUDA_ARCHITECTURES}}"
# Triton splits the list on spaces only; jetson-containers writes "87;110", and
# an entry such as "87;110" would be dropped as invalid.
export CUDA_ARCH_LIST="${CUDA_ARCH_LIST//;/ }"

# =============================================================================
# Backend: TensorRT (always built)
# =============================================================================
# Serves TensorRT engines (.plan) directly from C++.
# /usr/local/tensorrt comes first because build.py also uses it as TRT_ROOT for
# the TensorRT-LLM backend: both backends must link the same libnvinfer, or an
# engine built by one will not load in the other.
# cudastack's tarball layout splits TensorRT: headers in /usr/include, libs in
# /usr/local/cuda/targets/<arch>/lib. Gather them in /usr/local/tensorrt, the
# TRT_ROOT both TensorRT backends expect (tensorrt_llm's wheel does not create it).
CUDA_TARGET_LIB=/usr/local/cuda/targets/$(uname -m)-linux/lib
if [ ! -e /usr/local/tensorrt ] && [ -f /usr/include/NvInfer.h ] && [ -f "${CUDA_TARGET_LIB}/libnvinfer.so" ]; then
    mkdir -p /usr/local/tensorrt/include
    ln -s /usr/include/Nv*.h /usr/local/tensorrt/include/
    ln -s "${CUDA_TARGET_LIB}" /usr/local/tensorrt/lib
fi
TENSORRT_HOME=""
for dir in /usr/local/tensorrt /usr/local/cuda/targets/$(uname -m)-linux; do
    if [ -f "${dir}/include/NvInfer.h" ] && [ -f "${dir}/lib/libnvinfer.so" ] && [ -f "${dir}/lib/libnvinfer_plugin.so" ]; then
        TENSORRT_HOME="${dir}"
        break
    fi
done
if [ -z "${TENSORRT_HOME}" ]; then
    echo "ERROR: TensorRT (include/NvInfer.h, lib/libnvinfer.so, lib/libnvinfer_plugin.so) not found"
    exit 1
fi
echo "Using TensorRT home: ${TENSORRT_HOME}"

# The backend's find_library() only searches the system folders, where the
# bedrock image has no libnvinfer, so both libraries are passed as files.
# LIB_PATHS alone only adds -L and would not change which libnvinfer is linked.
BACKEND_ARGS=(
    --backend=tensorrt
    --extra-backend-cmake-arg="tensorrt:TRITON_TENSORRT_INCLUDE_PATHS=${TENSORRT_HOME}/include"
    --extra-backend-cmake-arg="tensorrt:TRITON_TENSORRT_LIB_PATHS=${TENSORRT_HOME}/lib"
    --extra-backend-cmake-arg="tensorrt:NVINFER_LIBRARY=${TENSORRT_HOME}/lib/libnvinfer.so"
    --extra-backend-cmake-arg="tensorrt:NVINFER_PLUGIN_LIBRARY=${TENSORRT_HOME}/lib/libnvinfer_plugin.so"
)
BACKENDS=(tensorrt)

# =============================================================================
# Backend: Python (always built)
# =============================================================================
# Runs models written as model.py (Whisper TRT-LLM, preprocessing, BLS). It is
# also the base of the vLLM backend, which is only a model.py.
# Its stub embeds the Python interpreter, so it needs the Python headers; check
# them here instead of failing after the core build.
PYTHON_INCLUDE=$(python3 -c 'import sysconfig; print(sysconfig.get_paths()["include"])')
if [ ! -f "${PYTHON_INCLUDE}/Python.h" ]; then
    echo "ERROR: Python.h not found in ${PYTHON_INCLUDE}"
    exit 1
fi

BACKEND_ARGS+=(--backend=python)
BACKENDS+=(python)

# =============================================================================
# Optional backends, in build order: onnxruntime pytorch tensorrtllm vllm
# =============================================================================
# Each one is built only when its framework is already installed in the image,
# so the same script serves any bedrock variant. A framework that is missing
# skips its backend; one that is present but incomplete stops the build.

# =============================================================================
# Backend: ONNX Runtime (built when the C/C++ ONNX Runtime is installed)
# =============================================================================
# Serves .onnx models with the CUDA and TensorRT execution providers.
# With TRITON_ONNXRUNTIME_LIB_PATHS set, the backend links the ONNX Runtime of
# the image. Without it, the backend's CMake tries to build ONNX Runtime from
# source inside a Docker image, which cannot run in this build.
# The onnxruntime package installs the C/C++ library and headers to
# /opt/onnxruntime/install and copies them to /usr/local. The pip wheel alone is
# not enough: it ships no headers.
ONNXRUNTIME_HOME=""
for dir in /usr/local /opt/onnxruntime/install; do
    if [ -f "${dir}/include/onnxruntime/onnxruntime_c_api.h" ] || [ -f "${dir}/lib/libonnxruntime.so" ]; then
        ONNXRUNTIME_HOME="${dir}"
        break
    fi
done

if [ -n "${ONNXRUNTIME_HOME}" ]; then
    # Half an install (headers without the library, or the reverse) is a broken
    # image, not a missing framework.
    if [ ! -f "${ONNXRUNTIME_HOME}/include/onnxruntime/onnxruntime_c_api.h" ] || [ ! -f "${ONNXRUNTIME_HOME}/lib/libonnxruntime.so" ]; then
        echo "ERROR: incomplete ONNX Runtime in ${ONNXRUNTIME_HOME} (needs include/onnxruntime/onnxruntime_c_api.h and lib/libonnxruntime.so)"
        exit 1
    fi
    echo "Using ONNX Runtime home: ${ONNXRUNTIME_HOME} ($(basename "$(readlink -f "${ONNXRUNTIME_HOME}/lib/libonnxruntime.so")"))"

    # build.py enables the TensorRT execution provider in the backend whenever
    # --enable-gpu is set. ONNX Runtime loads the provider library only when a
    # model asks for it, so a build without it still works for CUDA and CPU.
    if [ ! -f "${ONNXRUNTIME_HOME}/lib/libonnxruntime_providers_tensorrt.so" ]; then
        echo "WARNING: ONNX Runtime has no TensorRT execution provider; models that request it will fail to load"
    fi

    # In this mode the backend does not copy libonnxruntime.so or its providers
    # into backends/onnxruntime: they load from ${ONNXRUNTIME_HOME}/lib at run
    # time (checked by the smoke test below).
    BACKEND_ARGS+=(
        --backend=onnxruntime
        --extra-backend-cmake-arg="onnxruntime:TRITON_ONNXRUNTIME_INCLUDE_PATHS=${ONNXRUNTIME_HOME}/include/onnxruntime"
        --extra-backend-cmake-arg="onnxruntime:TRITON_ONNXRUNTIME_LIB_PATHS=${ONNXRUNTIME_HOME}/lib"
    )
    BACKENDS+=(onnxruntime)
else
    echo "Skipping ONNX Runtime backend: no C/C++ ONNX Runtime in /usr/local or /opt/onnxruntime/install"
fi

# =============================================================================
# Backend: PyTorch (built when torch is installed)
# =============================================================================
# Serves TorchScript (.pt) and AOT Inductor (.pt2) models from C++, with the
# torch of the image.
# find_spec locates the packages without importing them, so this works on a
# builder without a GPU and does not pay the torch import time.
find_package_dir() {
    python3 -c "import importlib.util, os, sys; s = importlib.util.find_spec(sys.argv[1]); print(os.path.dirname(s.origin) if s else '')" "$1"
}
TORCH_DIR=$(find_package_dir torch)

if [ -n "${TORCH_DIR}" ]; then
    # The pip wheel ships the C++ headers and libtorch next to the Python code.
    if [ ! -f "${TORCH_DIR}/include/torch/script.h" ] || [ ! -f "${TORCH_DIR}/lib/libtorch.so" ]; then
        echo "ERROR: incomplete torch in ${TORCH_DIR} (needs include/torch/script.h and lib/libtorch.so)"
        exit 1
    fi
    echo "Using torch: ${TORCH_DIR}"

    # The backend links the libraries of the image in place instead of copying
    # them into backends/pytorch (see the source patch below), so the library
    # paths may be a list.
    PYTORCH_LIB_PATHS="${TORCH_DIR}/lib"

    # Torch-TensorRT: linking libtorchtrt_runtime registers its TorchScript ops,
    # so models compiled with Torch-TensorRT load. Built in when the package is
    # installed. build.py turns it on with --enable-gpu, and the extra argument
    # below comes later on the CMake command line, so it wins.
    TORCHTRT_DIR=$(find_package_dir torch_tensorrt)
    if [ -n "${TORCHTRT_DIR}" ] && [ -f "${TORCHTRT_DIR}/lib/libtorchtrt_runtime.so" ]; then
        PYTORCH_TORCHTRT=ON
        PYTORCH_LIB_PATHS+=";${TORCHTRT_DIR}/lib"
    else
        PYTORCH_TORCHTRT=OFF
    fi

    # TorchVision: the backend only links libtorchvision so its ops (nms,
    # roi_align...) are registered; the r26.11 sources never define the macro
    # that would include its headers. That library comes from a C++ (CMake)
    # build of TorchVision; the pip wheel only has the Python extension
    # (torchvision/_C.so), which cannot be linked here.
    PYTORCH_TORCHVISION=OFF
    for dir in /opt/torchvision/lib /usr/local/lib; do
        if [ -f "${dir}/libtorchvision.so" ]; then
            PYTORCH_TORCHVISION=ON
            PYTORCH_LIB_PATHS+=";${dir}"
            break
        fi
    done
    echo "PyTorch backend: Torch-TensorRT ${PYTORCH_TORCHTRT}, TorchVision ${PYTORCH_TORCHVISION}"

    # With TRITON_PYTORCH_LIB_PATHS set, the backend skips its Docker-based
    # build, which copies libtorch out of an NGC PyTorch image.
    # A list of library paths makes the backend print "TRITON_PYTORCH_ENABLE_TORCHTRT
    # is on, but ..." even when Torch-TensorRT is found; the warning is harmless.
    BACKEND_ARGS+=(
        --backend=pytorch
        --extra-backend-cmake-arg="pytorch:TRITON_PYTORCH_INCLUDE_PATHS=${TORCH_DIR}/include;${TORCH_DIR}/include/torch/csrc/api/include"
        --extra-backend-cmake-arg="pytorch:TRITON_PYTORCH_LIB_PATHS=${PYTORCH_LIB_PATHS}"
        --extra-backend-cmake-arg="pytorch:TRITON_PYTORCH_ENABLE_TORCHTRT=${PYTORCH_TORCHTRT}"
        --extra-backend-cmake-arg="pytorch:TRITON_PYTORCH_ENABLE_TORCHVISION=${PYTORCH_TORCHVISION}"
    )
    BACKENDS+=(pytorch)
else
    echo "Skipping PyTorch backend: torch is not installed for $(command -v python3)"
fi

# =============================================================================
# Backend: TensorRT-LLM (built when tensorrt_llm is installed)
# =============================================================================
# Serves TensorRT-LLM engines with in-flight batching and the paged KV cache,
# through the C++ executor of the installed wheel (Whisper included).
# build.py clones the TensorRT-LLM mirror of triton-inference-server at the
# given tag and compiles triton_backend/inflight_batcher_llm: the headers come
# from that clone and the libraries from the wheel, so the tag has to match the
# wheel. It is read from the package metadata so a new wheel needs no edit here.
TRTLLM_DIR=$(find_package_dir tensorrt_llm)

if [ -n "${TRTLLM_DIR}" ]; then
    # The backend finds these in <site-packages>/tensorrt_llm of the Python
    # passed below; executorWorker is copied into backends/tensorrtllm.
    for file in libs/libtensorrt_llm.so libs/libnvinfer_plugin_tensorrt_llm.so bin/executorWorker; do
        if [ ! -f "${TRTLLM_DIR}/${file}" ]; then
            echo "ERROR: incomplete tensorrt_llm in ${TRTLLM_DIR} (missing ${file})"
            exit 1
        fi
    done

    # Its FindTensorRT only looks in /usr/local/tensorrt, the same TRT_ROOT that
    # build.py exports; the TensorRT section above prefers that folder so both
    # backends link one libnvinfer.
    if [ "${TENSORRT_HOME}" != /usr/local/tensorrt ]; then
        echo "ERROR: TensorRT-LLM backend needs TensorRT in /usr/local/tensorrt (found ${TENSORRT_HOME})"
        exit 1
    fi

    # Build requirements of inflight_batcher_llm that bedrock gets from other
    # packages: MPI (C and C++ wrappers), NCCL and the NVML stub to link against.
    for tool in mpicc mpicxx; do
        if ! command -v "${tool}" > /dev/null; then
            echo "ERROR: TensorRT-LLM backend needs MPI (${tool} not found)"
            exit 1
        fi
    done
    if [ ! -f /usr/include/nccl.h ] && [ ! -f /usr/local/cuda/include/nccl.h ]; then
        echo "ERROR: TensorRT-LLM backend needs NCCL (nccl.h not found)"
        exit 1
    fi
    if [ ! -f /usr/local/cuda/lib64/stubs/libnvidia-ml.so ]; then
        echo "ERROR: TensorRT-LLM backend needs the NVML stub (/usr/local/cuda/lib64/stubs/libnvidia-ml.so)"
        exit 1
    fi

    # Mirror tags are vX.Y.Z[rcN]; drop a local suffix such as "+jetson".
    TRTLLM_VERSION=$(python3 -c 'import importlib.metadata as m; print(m.version("tensorrt_llm"))')
    TRTLLM_TAG="v${TRTLLM_VERSION%%+*}"
    # Check the tag now: build.py would only fail on it after the core build.
    if ! git ls-remote --exit-code --tags https://github.com/triton-inference-server/TensorRT-LLM.git "refs/tags/${TRTLLM_TAG}" > /dev/null; then
        echo "ERROR: tag ${TRTLLM_TAG} (tensorrt_llm ${TRTLLM_VERSION}) not found in triton-inference-server/TensorRT-LLM"
        exit 1
    fi

    # build.py sets USE_CXX11_ABI=ON. A wheel built with the old ABI would only
    # fail at link time (--no-undefined), so follow what libtensorrt_llm exports.
    if nm -D --defined-only "${TRTLLM_DIR}/libs/libtensorrt_llm.so" | grep -q __cxx11; then
        TRTLLM_CXX11_ABI=ON
    else
        TRTLLM_CXX11_ABI=OFF
    fi
    echo "Using tensorrt_llm ${TRTLLM_VERSION}: ${TRTLLM_DIR} (tag ${TRTLLM_TAG}, CXX11 ABI ${TRTLLM_CXX11_ABI})"

    # Python3_EXECUTABLE: the backend locates the wheel in Python3_SITEARCH, so
    #   CMake must pick the Python that has tensorrt_llm, not another python3.
    # CMAKE_CUDA_ARCHITECTURES: the backend enables CUDA itself and does not read
    #   CUDA_ARCH_LIST.
    BACKEND_ARGS+=(
        --backend="tensorrtllm:${TRTLLM_TAG}"
        --extra-backend-cmake-arg="tensorrtllm:Python3_EXECUTABLE=$(python3 -c 'import sys; print(sys.executable)')"
        --extra-backend-cmake-arg="tensorrtllm:CMAKE_CUDA_ARCHITECTURES=${CUDA_ARCH_LIST// /;}"
        --extra-backend-cmake-arg="tensorrtllm:USE_CXX11_ABI=${TRTLLM_CXX11_ABI}"
    )
    BACKENDS+=(tensorrtllm)
else
    echo "Skipping TensorRT-LLM backend: tensorrt_llm is not installed for $(command -v python3)"
fi

# =============================================================================
# Backend: vLLM (built when vllm is installed)
# =============================================================================
# Triton's build.py installs model.py and its utils from the matching backend
# release. The Python backend runs that code with the vLLM wheel of this image.
if [ -n "$(find_package_dir vllm)" ]; then
    BACKEND_ARGS+=(--backend=vllm)
    BACKENDS+=(vllm)
else
    echo "Skipping vLLM backend: vllm is not installed for $(command -v python3)"
fi

echo "Backends to build: ${BACKENDS[*]}"

# =============================================================================
# Source checkout
# =============================================================================
# A clean tree every time, so files from an earlier build never leak in. The
# tag pins the server; build.py then clones core, common and every backend at
# the matching release branch (e.g. r26.11 for 2.75.0).
rm -rf "${TRITON_REPO_DIR}"
git clone --depth 1 --branch "v${TRITON_VERSION}" "${TRITON_REPO}" "${TRITON_REPO_DIR}"
cd "${TRITON_REPO_DIR}"

# =============================================================================
# PyTorch backend source patch
# =============================================================================
# Without a Docker image, the backend installs a fixed list of libraries from
# TRITON_PYTORCH_LIB_PATHS into backends/pytorch (PT_LIBS in its CMakeLists).
# That list matches the NGC PyTorch image, not the pip wheel: libjpeg.so.62,
# libbackend_with_compiler.so and libaoti_custom_ops.so are not in the torch
# 2.12 wheel, and the install would fail after the whole core build. The copies
# would also lose the rpath the wheel uses to find its CUDA libraries, and add
# ~700 MB of duplicates to the image.
# The patch empties that list, so the backend links libtorch in place; the
# rpath of libtriton_pytorch.so is set after the build.
# build.py only skips its own clone with --no-force-clone; the build folder is
# new here (it lives in the fresh checkout), so no other clone is stale.
if [[ " ${BACKENDS[*]} " == *" pytorch "* ]]; then
    TRITON_RELEASE_BRANCH="r$(sed -n 's/^ *"triton_container_version": "\([^"]*\)",$/\1/p' build.py)"
    git clone --depth 1 --branch "${TRITON_RELEASE_BRANCH}" \
        https://github.com/triton-inference-server/pytorch_backend.git "${TRITON_BUILD_DIR}/pytorch"
    # shellcheck disable=SC2016  # ${...} are CMake variables, matched literally
    sed -z -i 's|\(  FOREACH(plib ${PT_LIBS})\n    set(PT_LIB_PATHS ${PT_LIB_PATHS} "${TRITON_PYTORCH_LIB_PATHS}/${plib}")\)|  set(PT_LIBS "")\n\1|' \
        "${TRITON_BUILD_DIR}/pytorch/CMakeLists.txt"
    # A new backend release may move that block; stop here instead of after
    # the core build.
    if ! grep -q '^  set(PT_LIBS "")$' "${TRITON_BUILD_DIR}/pytorch/CMakeLists.txt"; then
        echo "ERROR: PyTorch backend ${TRITON_RELEASE_BRANCH}: library install block not found, update the patch"
        exit 1
    fi
    BACKEND_ARGS+=(--no-force-clone)
fi

# =============================================================================
# Build
# =============================================================================
# --no-container-build  the image is already a container, so compile here
#                       instead of inside the Docker build base of build.py.
# --enable-logging, --enable-stats, --enable-tracing
#                       server logs, per-model statistics, per-request tracing.
# --enable-metrics, --enable-cpu-metrics
#                       Prometheus endpoint (port 8002) with host CPU/memory.
#                       --enable-gpu-metrics stays off: it needs DCGM, which
#                       does not support the Jetson integrated GPU.
# --enable-gpu          CUDA support; it also turns on the device memory
#                       tracker of every backend, which links CUPTI.
# --endpoint=http/grpc  KServe v2 API on ports 8000 and 8001; build.py builds
#                       no endpoint by default.
# --backend=ensemble    chains models inside the server; only a core option.
# --backend=identity, square, repeat
#                       small test backends: transport, decoupled responses,
#                       streaming. Cheap to build and useful for smoke tests.
# "$@"                  extra build.py arguments, e.g. --dryrun or
#                       --no-core-build --no-force-clone to rebuild backends.
python3 build.py --no-container-build \
        --build-dir="${TRITON_BUILD_DIR}" \
        --install-dir="${TRITON_INSTALL_DIR}" \
        --build-parallel="${BUILD_PARALLEL}" \
        --enable-logging \
        --enable-stats \
        --enable-tracing \
        --enable-metrics \
        --enable-cpu-metrics \
        --enable-gpu \
        --endpoint=http \
        --endpoint=grpc \
        --backend=ensemble \
        --backend=identity \
        --backend=square \
        --backend=repeat \
        "${BACKEND_ARGS[@]}" \
        "$@"

# The stub embeds Python and must load the libpython used by the venv.
PYTHON_LIBDIR=$(/opt/venv/bin/python3 -c 'import sysconfig; print(sysconfig.get_config_var("LIBDIR"))')
patchelf --add-rpath "${PYTHON_LIBDIR}" "${TRITON_INSTALL_DIR}/backends/python/triton_python_backend_stub"

# =============================================================================
# PyTorch backend library paths
# =============================================================================
# The backend is installed with rpath $ORIGIN only. Point it at the libraries
# it links in place (torch, Torch-TensorRT, TorchVision); their own rpaths stay
# intact and find the rest (CUDA libraries of the wheel, libtorch_cpu...).
if [[ " ${BACKENDS[*]} " == *" pytorch "* ]]; then
    patchelf --set-rpath "\$ORIGIN:${PYTORCH_LIB_PATHS//;/:}" \
        "${TRITON_INSTALL_DIR}/backends/pytorch/libtriton_pytorch.so"
fi

# =============================================================================
# TensorRT-LLM backend library paths
# =============================================================================
# The backend links libtensorrt_llm and its plugins from the wheel, but is
# installed with rpath $ORIGIN only; NVIDIA's containers cover this with
# LD_LIBRARY_PATH. Add the wheel's libs/ and TensorRT instead, so the image
# needs no extra environment.
# trtllmExecutorWorker is the wheel's executorWorker copied into the backend
# folder (used in orchestrator mode); its own relative rpath no longer points
# at the wheel after the copy, so it gets the same paths.
if [[ " ${BACKENDS[*]} " == *" tensorrtllm "* ]]; then
    for file in libtriton_tensorrtllm.so trtllmExecutorWorker; do
        patchelf --set-rpath "\$ORIGIN:${TRTLLM_DIR}/libs:${TENSORRT_HOME}/lib" \
            "${TRITON_INSTALL_DIR}/backends/tensorrtllm/${file}"
    done
fi

# =============================================================================
# Python packages
# =============================================================================
TRITON_WHEEL_ARGS=()
if [[ " ${BACKENDS[*]} " == *" vllm "* ]]; then
    # The server wheel requests numpy<2. Downgrading the image's NumPy can
    # break the SciPy used by vLLM during model initialization.
    VLLM_NUMPY_VERSION=$(python3 -c 'from importlib.metadata import version; print(version("numpy"))')
    printf 'numpy==%s\n' "${VLLM_NUMPY_VERSION}" > "${TRITON_BUILD_DIR}/numpy-override.txt"
    TRITON_WHEEL_ARGS+=(--override "${TRITON_BUILD_DIR}/numpy-override.txt")
fi
# tritonclient is not produced by the server build; install the release that
# matches the server for the Dockerfile and test.py.
uv pip install "${TRITON_WHEEL_ARGS[@]}" "tritonclient[all]==${TRITON_VERSION}"
# tritonserver (in-process Python API) and tritonfrontend (its HTTP/gRPC
# frontends) are built with the server; only container builds install them.
uv pip install "${TRITON_WHEEL_ARGS[@]}" "${TRITON_INSTALL_DIR}"/python/triton*.whl

# =============================================================================
# Smoke test
# =============================================================================
# The binary starts, every backend folder is in place and the client imports.
# --help prints the usage to stderr and exits 1, so check the text instead.
"${TRITON_INSTALL_DIR}/bin/tritonserver" --help 2>&1 | grep -q '^Usage: tritonserver'
ls "${TRITON_INSTALL_DIR}"/backends

# Python-based backends have no shared library for the ldd check below.
if [[ " ${BACKENDS[*]} " == *" vllm "* ]]; then
    test -s "${TRITON_INSTALL_DIR}/backends/vllm/model.py"
fi

# Backends load framework libraries from the image (TensorRT, ONNX Runtime,
# PyTorch, TensorRT-LLM) instead of carrying copies. A library missing from the
# loader path would only show up when a model loads, so check every backend
# library, and the TensorRT-LLM worker, now.
# Every backend needs libtritonserver.so, which the server process loads from
# lib/ (rpath $ORIGIN/../lib of bin/tritonserver) before any backend; add that
# folder so ldd resolves it the same way.
for lib in "${TRITON_INSTALL_DIR}"/backends/*/libtriton_*.so "${TRITON_INSTALL_DIR}"/backends/tensorrtllm/trtllmExecutorWorker; do
    [ -e "${lib}" ] || continue
    if LD_LIBRARY_PATH="${TRITON_INSTALL_DIR}/lib:${LD_LIBRARY_PATH:-}" ldd "${lib}" | grep "not found"; then
        echo "ERROR: unresolved libraries in ${lib}"
        exit 1
    fi
done
python3 -c 'import tritonclient.grpc, tritonclient.http; print("tritonclient OK")'

# =============================================================================
# Upload
# =============================================================================
# Publishes the build so install.sh can skip it next time.
# twine sends the tritonserver and tritonfrontend wheels to the pip index;
# tritonclient is not uploaded, since it already comes from PyPI.
# tarpack stores paths relative to TRITON_INSTALL_DIR and extracts them under
# TARPACK_PREFIX (/usr/local by default), so the install side must run:
#   mkdir -p /opt/tritonserver
#   TARPACK_PREFIX=/opt/tritonserver tarpack install tritonserver-<version>
# The tarball holds only this folder: the installed Python packages, the apt
# runtime libraries and TensorRT/ONNX Runtime/torch/tensorrt_llm are not in it.
# A failed upload does not fail the build.
twine upload --verbose "${TRITON_INSTALL_DIR}"/python/triton*.whl || \
  echo "failed to upload wheel to ${TWINE_REPOSITORY_URL}"
tarpack upload "tritonserver-${TRITON_VERSION}" "${TRITON_INSTALL_DIR}" || \
  echo "failed to upload tarball"

echo "Triton Server ${TRITON_VERSION} built in $((SECONDS / 60)) min"
