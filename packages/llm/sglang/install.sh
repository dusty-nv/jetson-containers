#!/usr/bin/env bash
set -ex

if [ "$FORCE_BUILD" == "on" ] || [ -n "$SGLANG_REF" ]; then
	echo "Forcing build of sglang ${SGLANG_VERSION} (ref=${SGLANG_REF})"
	exit 1
fi

uv pip install "sglang[all]~=${SGLANG_VERSION}" || \
uv pip install "sglang[all]~=${SGLANG_VERSION_SPEC}"
