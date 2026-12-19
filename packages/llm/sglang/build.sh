#!/usr/bin/env bash
set -ex

: "${SGLANG_VERSION:?SGLANG_VERSION must be set}"
: "${PIP_WHEEL_DIR:?PIP_WHEEL_DIR must be set}"

PATCH_DIR="$(cd "$(dirname "$0")" && pwd)/patches"
REPO_URL="https://github.com/sgl-project/sglang"
REPO_DIR="/opt/sglang"
REF="${SGLANG_REF:-v${SGLANG_VERSION}}"

echo "Building SGLang ${SGLANG_VERSION} (${REF})"

rm -rf "${REPO_DIR}"
git init -q "${REPO_DIR}"
cd "${REPO_DIR}"
git fetch -q --depth 1 "${REPO_URL}" "${REF}"
git checkout -q FETCH_HEAD
COMMIT="$(git rev-parse --short=9 HEAD)"

for patch in "${PATCH_DIR}"/*.patch; do
  git apply --verbose "${patch}"
done

# a shallow checkout has no tags to get the version from
export SETUPTOOLS_SCM_PRETEND_VERSION="1.0.1.dev0+g${COMMIT}"
export CARGO_BUILD_JOBS=6 MAX_JOBS=6 CMAKE_BUILD_PARALLEL_LEVEL=6

uv pip install 'setuptools>=61' 'setuptools-rust>=1.11' 'setuptools-scm>=8' wheel

# The versions pinned in pyproject.toml are kept on purpose: the packages compiled
# for this GPU (flashinfer, sgl-kernel) were built at these versions, against this torch.
cd "${REPO_DIR}/python"
uv build --wheel --no-build-isolation . --out-dir "${PIP_WHEEL_DIR}"

# install this very wheel: by name, pip would pick the release from PyPI instead
WHEEL="$(ls "${PIP_WHEEL_DIR}"/sglang-*.whl)"
uv pip install --find-links "${PIP_WHEEL_DIR}" "sglang[all] @ file://${WHEEL}"

cd /
twine upload --verbose "${WHEEL}" || echo "failed to upload wheel to ${TWINE_REPOSITORY_URL}"
