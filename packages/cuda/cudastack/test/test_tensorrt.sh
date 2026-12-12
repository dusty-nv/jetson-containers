#!/usr/bin/env bash
set -e

# trtexec is copied to /usr/bin from the tarball, /usr/src/tensorrt/bin with the .deb packages
TRTEXEC=$(command -v trtexec || echo /usr/src/tensorrt/bin/trtexec)
"$TRTEXEC" --help > /dev/null
echo "trtexec found at $TRTEXEC"

python3 -c "import tensorrt; print('TensorRT version:', tensorrt.__version__)" || {
    echo "ERROR - failed to 'import tensorrt' under Python $(python3 --version)" >&2
    exit 1
}

# Build a tiny engine: this makes TensorRT dlopen() libnvinfer_builder_resource_sm*.so
# for the current GPU, which fails if the libraries are not on the loader search path.
# https://github.com/dusty-nv/jetson-containers/issues/1576
python3 - <<'PY'
import tensorrt as trt

logger = trt.Logger(trt.Logger.WARNING)
builder = trt.Builder(logger)
network = builder.create_network(0)
x = network.add_input("x", trt.float32, (1, 3, 16, 16))
y = network.add_activation(x, trt.ActivationType.RELU)
network.mark_output(y.get_output(0))
config = builder.create_builder_config()
engine = builder.build_serialized_network(network, config)
if engine is None:
    raise SystemExit("ERROR - TensorRT failed to build a test engine (see errors above)")
print(f"TensorRT engine build OK ({engine.nbytes} bytes)")
PY
