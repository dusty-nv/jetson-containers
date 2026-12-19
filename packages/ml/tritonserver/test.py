#!/usr/bin/env python3
"""Functional test of the tritonserver package (jetson-containers runs it as test.py).

Checks the build the way a user would use it, one PASS/FAIL line per check:

  backend libraries   every backends/*/libtriton_*.so loads (dlopen) with its
                      dependencies
  server              starts, KServe v2 metadata and extensions, model states
  inference           one tiny model per built backend, compared with the
                      expected output:
                        ensemble       identity -> tensorrt
                        identity       OUTPUT0 = INPUT0 (HTTP and gRPC)
                        square         N responses containing N (including N=0)
                        repeat         decoupled model, responses over a gRPC stream
                        tensorrt       OUTPUT0 = INPUT0 + INPUT0, engine built here
                        python         OUTPUT0 = INPUT0 * 2
                        python_bls     python model calling tensorrt (BLS)
                        onnxruntime    ONNX Add, CUDA execution provider
                        onnxruntime_trt  same model, TensorRT execution provider
                        pytorch        TorchScript x + x on the GPU
                        torchvision    TorchScript calling torchvision::nms
                        tensorrtllm    one-layer Llama generates two known tokens
                        vllm           one-layer Llama completes a local text prompt
  server features     system shared memory, model unload/load (explicit model
                      control), statistics, trace/log settings, Prometheus metrics
  python API          in-process server from the tritonserver wheel

Optional backends are tested only when build.sh built them (backends/<name>
exists). Exits 1 on any failure and prints the model load errors and the end of
the server log.

Usage:
  python3 test.py [--install-dir /opt/tritonserver] [--port-base 18000] [--keep]
"""

import argparse
import base64
import json
import os
import queue
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import time
import urllib.request
from contextlib import ExitStack
from pathlib import Path

import numpy as np

SHAPE = [1, 4]
DATA = np.arange(4, dtype=np.float32).reshape(SHAPE)
# Ensemble is compiled into Triton core. Plugin order follows build.sh.
BACKEND_ORDER = ("ensemble", "identity", "square", "repeat", "tensorrt", "python", "onnxruntime", "pytorch", "tensorrtllm", "vllm")

IO_TEMPLATE = """
max_batch_size: 0
input [ {{ name: "{input}", data_type: TYPE_FP32, dims: {shape} }} ]
output [ {{ name: "{output}", data_type: TYPE_FP32, dims: {shape} }} ]
"""
IO_CONFIG = IO_TEMPLATE.format(input="INPUT0", output="OUTPUT0", shape=SHAPE)
# TorchScript models have no tensor names: the backend maps INPUT__<i> and
# OUTPUT__<i> to the position of the forward() argument and result.
TORCH_IO_CONFIG = IO_TEMPLATE.format(input="INPUT__0", output="OUTPUT__0", shape=SHAPE)

# ONNX graph with one Add node: OUTPUT0 = INPUT0 + INPUT0, FP32 [1, 4], opset 17,
# IR version 8. Embedded so the test does not need the onnx package; generated
# with onnx.helper and checked with onnx.checker and onnxruntime 1.29.0.
ONNX_ADD_MODEL = base64.b64decode(
    "CAgSC3RyaXRvbi10ZXN0OloKHgoGSU5QVVQwCgZJTlBVVDASB09VVFBVVDAiA0FkZBIDYWRkWhgKBklOUFVUMBIOCgwI"
    "ARIICgIIAQoCCARiGQoHT1VUUFVUMBIOCgwIARIICgIIAQoCCARCBAoAEBE="
)

# numpy hides the real failure behind a generic "source directory" message; the
# chained exception is the actual cause (e.g. a C extension that fails to load).
PYTHON_IMPORTS = """
try:
    import numpy as np
except ImportError as exc:
    raise ImportError(f"{exc} | cause: {exc.__cause__!r}") from exc
import triton_python_backend_utils as pb_utils
"""

PYTHON_MODEL = (
    PYTHON_IMPORTS
    + """

class TritonPythonModel:
    def execute(self, requests):
        responses = []
        for request in requests:
            x = pb_utils.get_input_tensor_by_name(request, "INPUT0").as_numpy()
            out = pb_utils.Tensor("OUTPUT0", (x * 2).astype(np.float32))
            responses.append(pb_utils.InferenceResponse(output_tensors=[out]))
        return responses
"""
)

# Business Logic Scripting: a Python model sends its own request to another
# model inside the server.
PYTHON_BLS_MODEL = (
    PYTHON_IMPORTS
    + """

class TritonPythonModel:
    def execute(self, requests):
        responses = []
        for request in requests:
            x = pb_utils.get_input_tensor_by_name(request, "INPUT0")
            inner = pb_utils.InferenceRequest(
                model_name="tensorrt", requested_output_names=["OUTPUT0"], inputs=[x]
            ).exec()
            if inner.has_error():
                raise pb_utils.TritonModelException(inner.error().message())
            out = pb_utils.get_output_tensor_by_name(inner, "OUTPUT0")
            responses.append(pb_utils.InferenceResponse(output_tensors=[out]))
        return responses
"""
)

ENSEMBLE_CONFIG = (
    IO_CONFIG
    + """
ensemble_scheduling {
  step [
    {
      model_name: "identity"
      model_version: -1
      input_map { key: "INPUT0" value: "INPUT0" }
      output_map { key: "OUTPUT0" value: "identity_output" }
    },
    {
      model_name: "tensorrt"
      model_version: -1
      input_map { key: "INPUT0" value: "identity_output" }
      output_map { key: "OUTPUT0" value: "OUTPUT0" }
    }
  ]
}
"""
)

# The repeat backend sends one response per element of IN, so the model must
# be decoupled; its input and output names, types and shapes are fixed.
REPEAT_CONFIG = """
backend: "repeat"
max_batch_size: 0
model_transaction_policy { decoupled: true }
input [
  { name: "IN", data_type: TYPE_INT32, dims: [ -1 ] },
  { name: "DELAY", data_type: TYPE_UINT32, dims: [ -1 ] },
  { name: "WAIT", data_type: TYPE_UINT32, dims: [ 1 ] }
]
output [
  { name: "OUT", data_type: TYPE_INT32, dims: [ 1 ] },
  { name: "IDX", data_type: TYPE_UINT32, dims: [ 1 ] }
]
"""

SQUARE_CONFIG = """
backend: "square"
max_batch_size: 0
model_transaction_policy { decoupled: true }
input [{ name: "IN", data_type: TYPE_INT32, dims: [1] }]
output [{ name: "OUT", data_type: TYPE_INT32, dims: [1] }]
instance_group [{ kind: KIND_CPU }]
"""

LLM_CONFIG = """
backend: "tensorrtllm"
max_batch_size: 1
instance_group [{ kind: KIND_CPU, count: 1 }]
input [
  { name: "input_ids", data_type: TYPE_INT32, dims: [-1] },
  { name: "input_lengths", data_type: TYPE_INT32, dims: [1], reshape: { shape: [] } },
  { name: "request_output_len", data_type: TYPE_INT32, dims: [1], reshape: { shape: [] } },
  { name: "runtime_top_k", data_type: TYPE_INT32, dims: [1], reshape: { shape: [] } },
  { name: "end_id", data_type: TYPE_INT32, dims: [1], reshape: { shape: [] } }
]
output [
  { name: "output_ids", data_type: TYPE_INT32, dims: [-1, -1] },
  { name: "sequence_length", data_type: TYPE_INT32, dims: [-1] }
]
parameters { key: "tokenizer_dir" value: { string_value: "" } }
parameters { key: "xgrammar_tokenizer_info_path" value: { string_value: "" } }
parameters { key: "guided_decoding_backend" value: { string_value: "" } }
parameters { key: "gpt_model_type" value: { string_value: "inflight_fused_batching" } }
parameters { key: "max_tokens_in_paged_kv_cache" value: { string_value: "128" } }
parameters { key: "exclude_input_in_output" value: { string_value: "false" } }
"""

ORT_TENSORRT_CONFIG = (
    IO_CONFIG
    + """
optimization { execution_accelerators { gpu_execution_accelerator: [ { name: "tensorrt" } ] } }
"""
)

# Two pairs of overlapping boxes: NMS (IoU 0.5) keeps the higher score of each.
NMS_BOXES = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [20, 20, 30, 30], [21, 21, 31, 31]], dtype=np.float32)
NMS_SCORES = np.array([0.9, 0.8, 0.7, 0.6], dtype=np.float32)
NMS_KEEP = [0, 2]
NMS_CONFIG = """
max_batch_size: 0
input [
  { name: "INPUT__0", data_type: TYPE_FP32, dims: [ 4, 4 ] },
  { name: "INPUT__1", data_type: TYPE_FP32, dims: [ 4 ] }
]
output [ { name: "OUTPUT__0", data_type: TYPE_INT64, dims: [ -1 ] } ]
"""

# Loads libtritonserver.so first, as the server process does, so each backend
# resolves its TRITONSERVER_* symbols and the rest through its own rpath.
LOAD_BACKEND = """
import ctypes, sys
ctypes.CDLL(sys.argv[1], mode=ctypes.RTLD_GLOBAL)
ctypes.CDLL(sys.argv[2]).TRITONBACKEND_ModelInstanceExecute
"""

PYTHON_API = """
import sys
import numpy as np
import tritonserver

server = tritonserver.Server(
    model_repository=sys.argv[1],
    backend_directory=sys.argv[2],
    model_control_mode=tritonserver.ModelControlMode.EXPLICIT,
    # Built without DCGM (--enable-gpu-metrics is off).
    gpu_metrics=False,
).start(wait_until_ready=True)
server.load("identity")
data = np.arange(4, dtype=np.float32).reshape(1, 4)
# Release Triton's output buffers before stopping the in-process server.
outputs = [np.from_dlpack(r.outputs["OUTPUT0"]).copy() for r in server.model("identity").infer(inputs={"INPUT0": data})]
server.stop()
assert len(outputs) == 1 and np.array_equal(outputs[0], data), outputs
print(outputs[0].tolist())
"""


class Report:
    def __init__(self):
        self.failures = []

    def run(self, label, func, *args):
        try:
            detail = func(*args)
        except Exception as exc:
            self.fail(label, f"{type(exc).__name__}: {exc}")
            return
        print(f"PASS  {label}" + (f": {detail}" if detail else ""))

    def fail(self, label, reason):
        self.failures.append(label)
        print(f"FAIL  {label}: {reason}")


# =============================================================================
# Model repository
# =============================================================================


def write_model(repo, name, config, files=None):
    version_dir = repo / name / "1"
    version_dir.mkdir(parents=True)
    (repo / name / "config.pbtxt").write_text(f'name: "{name}"\n{config}')
    for filename, content in (files or {}).items():
        mode = "wb" if isinstance(content, bytes) else "w"
        with open(version_dir / filename, mode) as handle:
            handle.write(content)


def build_tensorrt_engine():
    """Serialize a one-layer engine (x + x) with the TensorRT in this image."""
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    x = network.add_input("INPUT0", trt.float32, tuple(SHAPE))
    layer = network.add_elementwise(x, x, trt.ElementWiseOperation.SUM)
    layer.get_output(0).name = "OUTPUT0"
    network.mark_output(layer.get_output(0))
    plan = builder.build_serialized_network(network, builder.create_builder_config())
    if plan is None:
        raise RuntimeError("TensorRT could not build the test engine")
    return bytes(plan)


def write_llm_model(repo):
    """Generate an offline Llama checkpoint whose next token is (token + 1) % 32."""
    from safetensors.numpy import save_file

    hidden, vocab = 128, 32
    config = dict(
        architecture="LlamaForCausalLM", dtype="float16", hidden_size=hidden,
        num_hidden_layers=1, num_attention_heads=2, vocab_size=vocab,
        intermediate_size=hidden, max_position_embeddings=64, hidden_act="silu",
        position_embedding_type="rope_gpt_neox",
    )
    # Zero attention and MLP weights preserve each embedding on the residual path.
    # Shifting the output projection makes token i+1 the unique greedy winner.
    embedding = np.eye(vocab, hidden, dtype=np.float16)
    norm = np.ones(hidden, dtype=np.float16)
    weights = {
        "transformer.vocab_embedding.weight": embedding,
        "transformer.ln_f.weight": norm,
        "lm_head.weight": np.roll(embedding, 1, axis=0),
    }
    prefix = "transformer.layers.0."
    for layer in ("input_layernorm", "post_layernorm"):
        weights[prefix + layer + ".weight"] = norm
    for layer in ("attention.qkv", "attention.dense", "mlp.fc", "mlp.gate", "mlp.proj"):
        rows = 3 * hidden if layer == "attention.qkv" else hidden
        weights[prefix + layer + ".weight"] = np.zeros((rows, hidden), dtype=np.float16)

    engine = repo.parent / "llm_engine"
    with tempfile.TemporaryDirectory(dir=repo.parent) as tmp:
        checkpoint = Path(tmp)
        (checkpoint / "config.json").write_text(json.dumps(config))
        save_file(weights, str(checkpoint / "rank0.safetensors"))
        subprocess.run([
            "trtllm-build", "--checkpoint_dir", tmp, "--output_dir", str(engine),
            "--max_batch_size", "1", "--max_input_len", "8", "--max_seq_len", "16",
            "--max_num_tokens", "16", "--max_beam_width", "1",
            "--context_fmha", "disable", "--use_paged_context_fmha", "disable",
            "--log_level", "warning",
        ], cwd=tmp, check=True, timeout=300)
    engine_path = 'parameters { key: "gpt_model_path" value: { string_value: %s } }' % json.dumps(str(engine))
    write_model(repo, "tensorrtllm", LLM_CONFIG + engine_path)


def write_vllm_model(repo):
    """Generate Hugging Face weights and a tokenizer for the sequence one, two, three."""
    from safetensors.numpy import save_file
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import LlamaConfig, PreTrainedTokenizerFast

    checkpoint = repo.parent / "vllm_checkpoint"
    hidden, vocab = 128, 32
    config = LlamaConfig(
        vocab_size=vocab, hidden_size=hidden, intermediate_size=hidden, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=64,
        architectures=["LlamaForCausalLM"], tie_word_embeddings=False, dtype="float16",
    )
    config.save_pretrained(checkpoint)
    tokens = ["<unk>", "<s>", "</s>", "one", "two", "three"] + [f"token{i}" for i in range(6, vocab)]
    tokenizer = Tokenizer(WordLevel({token: i for i, token in enumerate(tokens)}, unk_token="<unk>"))
    tokenizer.pre_tokenizer = Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, unk_token="<unk>", bos_token="<s>", eos_token="</s>"
    ).save_pretrained(checkpoint)

    embedding = np.eye(vocab, hidden, dtype=np.float16)
    norm = np.ones(hidden, dtype=np.float16)
    weights = {"model.embed_tokens.weight": embedding, "model.norm.weight": norm,
               "lm_head.weight": np.roll(embedding, 1, axis=0)}
    for layer in ("input_layernorm", "post_attention_layernorm"):
        weights[f"model.layers.0.{layer}.weight"] = norm
    for layer in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                  "mlp.up_proj", "mlp.gate_proj", "mlp.down_proj"):
        weights[f"model.layers.0.{layer}.weight"] = np.zeros((hidden, hidden), dtype=np.float16)
    save_file(weights, str(checkpoint / "model.safetensors"), metadata={"format": "pt"})

    engine = dict(model=str(checkpoint), dtype="float16", enforce_eager=True, max_model_len=32,
                  max_num_seqs=1, gpu_memory_utilization=0.1, kv_cache_memory_bytes=16 * 1024 * 1024)
    write_model(repo, "vllm", 'backend: "vllm"\ninstance_group [{ kind: KIND_MODEL, count: 1 }]',
                {"model.json": json.dumps(engine)})


def torchscript(module):
    import io

    import torch

    buffer = io.BytesIO()
    torch.jit.save(torch.jit.script(module), buffer)
    return buffer.getvalue()


def build_torch_models():
    import torch

    class Double(torch.nn.Module):
        def forward(self, x):
            return x + x

    class Nms(torch.nn.Module):
        def forward(self, boxes, scores):
            return torch.ops.torchvision.nms(boxes, scores, 0.5)

    double = torchscript(Double())
    try:
        # Registers torchvision::nms so the module can be scripted.
        import torchvision  # noqa: F401

        nms = torchscript(Nms())
    except Exception as exc:
        print(f"note: torchvision model not built ({type(exc).__name__}: {exc})")
        nms = None
    return double, nms, torch.__version__


def linked_library(path, name):
    """Return the path ldd resolves for the library `name` linked by `path`."""
    for line in subprocess.run(["ldd", str(path)], capture_output=True, text=True).stdout.splitlines():
        if name in line and "=>" in line:
            return line.split("=>")[1].split("(")[0].strip()
    return None


def build_repository(repo, backends_dir):
    """Write the test models for the backends in backends_dir; return the model names."""
    models = ["ensemble", "identity", "identity_control", "square", "repeat", "tensorrt", "python", "python_bls"]
    write_model(repo, "identity", 'backend: "identity"' + IO_CONFIG)
    # Unloaded and reloaded by the model control check, so the ensemble keeps
    # its own identity step.
    write_model(repo, "identity_control", 'backend: "identity"' + IO_CONFIG)
    write_model(repo, "square", SQUARE_CONFIG)
    write_model(repo, "repeat", REPEAT_CONFIG)
    write_model(repo, "python", 'backend: "python"' + IO_CONFIG, {"model.py": PYTHON_MODEL})
    write_model(repo, "python_bls", 'backend: "python"' + IO_CONFIG, {"model.py": PYTHON_BLS_MODEL})
    write_model(repo, "tensorrt", 'platform: "tensorrt_plan"' + IO_CONFIG, {"model.plan": build_tensorrt_engine()})
    write_model(repo, "ensemble", 'platform: "ensemble"' + ENSEMBLE_CONFIG)

    ort_lib = backends_dir / "onnxruntime" / "libtriton_onnxruntime.so"
    if ort_lib.exists():
        write_model(repo, "onnxruntime", 'backend: "onnxruntime"' + IO_CONFIG, {"model.onnx": ONNX_ADD_MODEL})
        models.append("onnxruntime")
        # build.sh only warns when ONNX Runtime has no TensorRT provider.
        libonnxruntime = linked_library(ort_lib, "libonnxruntime.so")
        if libonnxruntime and (Path(libonnxruntime).parent / "libonnxruntime_providers_tensorrt.so").exists():
            write_model(
                repo, "onnxruntime_trt", 'backend: "onnxruntime"' + ORT_TENSORRT_CONFIG, {"model.onnx": ONNX_ADD_MODEL}
            )
            models.append("onnxruntime_trt")

    pytorch_lib = backends_dir / "pytorch" / "libtriton_pytorch.so"
    if pytorch_lib.exists():
        double, nms, torch_version = build_torch_models()
        write_model(repo, "pytorch", 'platform: "pytorch_libtorch"' + TORCH_IO_CONFIG, {"model.pt": double})
        models.append("pytorch")
        # TorchVision ops are only registered when build.sh linked libtorchvision.
        if nms and linked_library(pytorch_lib, "libtorchvision"):
            write_model(repo, "torchvision", 'platform: "pytorch_libtorch"' + NMS_CONFIG, {"model.pt": nms})
            models.append("torchvision")
        print(f"torch {torch_version}")
    return models


# =============================================================================
# Checks
# =============================================================================


def check_backend_library(install_dir, lib):
    result = subprocess.run(
        [sys.executable, "-c", LOAD_BACKEND, str(install_dir / "lib" / "libtritonserver.so"), str(lib)],
        capture_output=True,
        text=True,
        timeout=300,
    )
    if result.returncode != 0:
        raise RuntimeError((result.stderr.strip().splitlines() or ["exit code %d" % result.returncode])[-1])


def wait_live(client, server, timeout_s):
    # /v2/health/ready stays non-200 while any model is UNAVAILABLE (strict
    # readiness), so wait for /v2/health/live and check each model on its own.
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"tritonserver exited with code {server.returncode}")
        try:
            if client.is_server_live() and client.get_model_repository_index():
                return
        except Exception:
            pass
        time.sleep(1)
    raise RuntimeError(f"tritonserver not live after {timeout_s} s")


def check_metadata(http):
    metadata = http.get_server_metadata()
    required = {"model_repository", "system_shared_memory", "statistics", "trace", "logging", "binary_tensor_data"}
    missing = required - set(metadata["extensions"])
    if missing:
        raise RuntimeError(f"missing extensions {sorted(missing)}")
    return f"version {metadata['version']}, {len(metadata['extensions'])} extensions"


def check_models_loaded(http, models):
    index = {entry["name"]: entry for entry in http.get_model_repository_index()}
    problems = []
    for name in models:
        entry = index.get(name, {})
        if entry.get("state") != "READY":
            reason = entry.get("reason", "not in the repository index").strip().replace("\n", " | ")
            problems.append(f"{name}={entry.get('state', '?')} ({reason})")
    if problems:
        raise RuntimeError("; ".join(problems))
    return f"{len(models)} models READY"


def infer(module, client, model, inputs, output_names):
    tensors = []
    for name, data in inputs.items():
        tensor = module.InferInput(name, list(data.shape), module_dtype(data))
        tensor.set_data_from_numpy(data)
        tensors.append(tensor)
    outputs = [module.InferRequestedOutput(name) for name in output_names]
    result = client.infer(model, tensors, outputs=outputs)
    return [result.as_numpy(name) for name in output_names]


def module_dtype(data):
    from tritonclient.utils import np_to_triton_dtype

    return np_to_triton_dtype(data.dtype)


def check_inference(module, client, model, inputs, output_name, expected):
    if not client.is_model_ready(model):
        raise RuntimeError("model not ready (see model load errors)")
    (output,) = infer(module, client, model, inputs, [output_name])
    if output.shape != np.asarray(expected).shape or not np.allclose(output, expected):
        raise RuntimeError(f"got {output.tolist()}, expected {np.asarray(expected).tolist()}")
    return str(output.tolist())


def check_stream(grpcclient, grpc, model, arrays, outputs, expected):
    """Compare all decoupled responses through Triton's final completion flag."""
    inputs = []
    for name, data in arrays.items():
        tensor = grpcclient.InferInput(name, list(data.shape), module_dtype(data))
        tensor.set_data_from_numpy(data)
        inputs.append(tensor)

    responses = queue.Queue()
    grpc.start_stream(callback=lambda result, error: responses.put((result, error)), stream_timeout=30)
    try:
        grpc.async_stream_infer(model, inputs, enable_empty_final_response=True)
        received = []
        while True:
            result, error = responses.get(timeout=30)
            if error:
                raise RuntimeError(str(error))
            response = result.get_response()
            if response.outputs:
                received.append(tuple(result.as_numpy(name).item() for name in outputs))
            if response.parameters["triton_final_response"].bool_param:
                break
    finally:
        grpc.stop_stream(cancel_requests=True)
    if received != expected:
        raise RuntimeError(f"got {received}, expected {expected}")
    return f"{len(received)} responses {received}"


def check_llm(module, client):
    inputs = {
        "input_ids": np.array([[3, 4]], dtype=np.int32),
        "input_lengths": np.array([[2]], dtype=np.int32),
        "request_output_len": np.array([[2]], dtype=np.int32),
        "runtime_top_k": np.array([[1]], dtype=np.int32),
        "end_id": np.array([[31]], dtype=np.int32),
    }
    ids, lengths = infer(module, client, "tensorrtllm", inputs, ["output_ids", "sequence_length"])
    if not np.array_equal(ids, [[[3, 4, 5, 6]]]) or not np.array_equal(lengths, [[4]]):
        raise RuntimeError(f"got tokens {ids.tolist()}, lengths {lengths.tolist()}; expected [[[3, 4, 5, 6]]], [[4]]")
    return f"tokens {ids[0, 0].tolist()}"


def check_vllm(http_port):
    request = urllib.request.Request(
        f"http://127.0.0.1:{http_port}/v2/models/vllm/generate",
        data=json.dumps({"text_input": "one", "exclude_input_in_output": True,
                         "parameters": {"temperature": 0.0, "max_tokens": 2}}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        text = json.load(response)["text_output"]
    if text.strip() != "two three":
        raise RuntimeError(f"got {text!r}, expected 'two three'")
    return text


def check_system_shared_memory(httpclient, http):
    """identity with input and output in POSIX shared memory instead of the request body."""
    import tritonclient.utils.shared_memory as shm

    size = DATA.nbytes
    key = f"/triton_test_{os.getpid()}"
    with ExitStack() as cleanup:
        regions = {}
        for role in ("input", "output"):
            name = f"test_{role}"
            region_key = f"{key}_{role}"
            regions[role] = shm.create_shared_memory_region(name, region_key, size)
            cleanup.callback(shm.destroy_shared_memory_region, regions[role])
            http.register_system_shared_memory(name, region_key, size)
            cleanup.callback(http.unregister_system_shared_memory, name)
        shm.set_shared_memory_region(regions["input"], [DATA])
        tensor = httpclient.InferInput("INPUT0", SHAPE, "FP32")
        tensor.set_shared_memory("test_input", size)
        output = httpclient.InferRequestedOutput("OUTPUT0")
        output.set_shared_memory("test_output", size)
        http.infer("identity", [tensor], outputs=[output])
        result = shm.get_contents_as_numpy(regions["output"], np.float32, SHAPE)
        if not np.array_equal(result, DATA):
            raise RuntimeError(f"got {result.tolist()}, expected {DATA.tolist()}")
        return str(result.tolist())


def check_model_control(httpclient, http):
    """Explicit model control: unload, confirm, load again and infer."""
    http.unload_model("identity_control")
    deadline = time.time() + 30
    while http.is_model_ready("identity_control"):
        if time.time() > deadline:
            raise RuntimeError("still ready 30 s after unload")
        time.sleep(0.5)
    http.load_model("identity_control")
    check_inference(httpclient, http, "identity_control", {"INPUT0": DATA}, "OUTPUT0", DATA)
    return "unload, load, infer"


def check_statistics(http):
    stats = http.get_inference_statistics("tensorrt")["model_stats"][0]
    count = int(stats["inference_stats"]["success"]["count"])
    if count < 1:
        raise RuntimeError(f"success count {count}")
    return f"tensorrt success count {count}"


def check_settings(http):
    trace = http.get_trace_settings()
    log = http.get_log_settings()
    return f"trace_level {trace.get('trace_level')}, log_verbose_level {log.get('log_verbose_level')}"


def check_metrics(metrics_port):
    metrics = urllib.request.urlopen(f"http://localhost:{metrics_port}/metrics", timeout=5).read().decode()
    expected = ['nv_inference_count{model="tensorrt"', "nv_cpu_utilization"]
    missing = [name for name in expected if name not in metrics]
    if missing:
        raise RuntimeError(f"missing {missing}")
    return "nv_inference_count, nv_cpu_utilization"


def check_python_api(install_dir, repo, workdir):
    # The in-process server runs in its own process with its own repository,
    # holding only the identity model.
    api_repo = workdir / "python_api_models"
    shutil.copytree(repo / "identity", api_repo / "identity")
    result = subprocess.run(
        [sys.executable, "-c", PYTHON_API, str(api_repo), str(install_dir / "backends")],
        capture_output=True,
        text=True,
        timeout=300,
    )
    if result.returncode != 0:
        raise RuntimeError(f"exit code {result.returncode}\n{result.stderr.strip()}")
    return result.stdout.strip().splitlines()[-1]


# =============================================================================
# Main
# =============================================================================


def print_failure_context(log_path):
    lines = log_path.read_text().splitlines(keepends=True)
    print(f"\nlast lines of {log_path}:")
    print("".join(lines[-40:]))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--install-dir", default=os.environ.get("TRITON_INSTALL_DIR", "/opt/tritonserver"))
    parser.add_argument("--port-base", type=int, default=18000, help="HTTP port; gRPC and metrics use +1 and +2")
    parser.add_argument("--timeout", type=int, default=300, help="seconds to wait for the server to start")
    parser.add_argument("--keep", action="store_true", help="keep the model repository and server log")
    args = parser.parse_args()

    print("testing tritonserver...")
    import tritonclient.grpc as grpcclient
    import tritonclient.http as httpclient

    install_dir = Path(args.install_dir)
    backends_dir = install_dir / "backends"
    report = Report()

    # --- Backend libraries ------------------------------------------------
    installed = {path.name for path in backends_dir.iterdir() if path.is_dir()}
    for name in BACKEND_ORDER:
        if name in installed and name != "vllm":  # vLLM runs through the Python backend.
            lib = backends_dir / name / f"libtriton_{name}.so"
            report.run(f"load {name} backend", check_backend_library, install_dir, lib)
    for name in sorted(installed.difference(BACKEND_ORDER)):
        report.fail(name, "installed backend has no inference test")

    # --- Server -----------------------------------------------------------
    http_port, grpc_port, metrics_port = args.port_base, args.port_base + 1, args.port_base + 2
    workdir = Path(tempfile.mkdtemp(prefix="triton-test-"))
    repo = workdir / "models"
    log_path = workdir / "server.log"
    models = build_repository(repo, backends_dir)
    if "tensorrtllm" in installed:
        report.run("prepare TensorRT-LLM engine", write_llm_model, repo)
        models.append("tensorrtllm")
    if "vllm" in installed:
        report.run("prepare vLLM model", write_vllm_model, repo)
        models.append("vllm")

    command = [
        str(install_dir / "bin" / "tritonserver"),
        f"--model-repository={repo}",
        f"--backend-directory={backends_dir}",
        "--http-address=127.0.0.1",
        "--grpc-address=127.0.0.1",
        f"--http-port={http_port}",
        f"--grpc-port={grpc_port}",
        f"--metrics-port={metrics_port}",
        # Explicit mode enables the load/unload API; --load-model=* still
        # loads the whole repository at startup.
        "--model-control-mode=explicit",
        "--load-model=*",
        # Keep serving when one model fails, so the other checks still run.
        "--exit-on-error=false",
        "--log-verbose=0",
    ]
    # The backend stub embeds Python and must load the active interpreter's libpython.
    server_env = os.environ.copy()
    libdir = sysconfig.get_config_var("LIBDIR")
    if libdir:
        server_env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, (libdir, server_env.get("LD_LIBRARY_PATH"))))
    help_text = subprocess.run(
        [command[0], "--help"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=server_env
    ).stdout
    if "--allow-client-shm" in help_text:
        command.append("--allow-client-shm=true")
    log_file = open(log_path, "w")
    server = subprocess.Popen(command, stdout=log_file, stderr=subprocess.STDOUT, env=server_env)
    http = httpclient.InferenceServerClient(f"localhost:{http_port}")
    grpc = grpcclient.InferenceServerClient(f"localhost:{grpc_port}")
    try:
        wait_live(http, server, args.timeout)
        report.run("server metadata", check_metadata, http)
        report.run("model loading", check_models_loaded, http, models)

        double = {"INPUT0": DATA}
        report.run("ensemble", check_inference, httpclient, http, "ensemble", double, "OUTPUT0", DATA * 2)
        report.run("identity (HTTP)", check_inference, httpclient, http, "identity", double, "OUTPUT0", DATA)
        report.run("identity (gRPC)", check_inference, grpcclient, grpc, "identity", double, "OUTPUT0", DATA)
        for value in (3, 0):
            square = {"IN": np.array([value], dtype=np.int32)}
            report.run(f"square({value})", check_stream, grpcclient, grpc, "square", square, ["OUT"], [(value,)] * value)
        repeat = {
            "IN": np.array([4, 5, 6], dtype=np.int32),
            "DELAY": np.zeros(3, np.uint32),
            "WAIT": np.zeros(1, np.uint32),
        }
        report.run(
            "repeat (gRPC)", check_stream, grpcclient, grpc, "repeat", repeat,
            ["IDX", "OUT"], [(0, 4), (1, 5), (2, 6)],
        )
        report.run("tensorrt", check_inference, httpclient, http, "tensorrt", double, "OUTPUT0", DATA * 2)
        report.run("python", check_inference, httpclient, http, "python", double, "OUTPUT0", DATA * 2)
        report.run("python BLS", check_inference, httpclient, http, "python_bls", double, "OUTPUT0", DATA * 2)
        for model in ("onnxruntime", "onnxruntime_trt"):
            if model in models:
                report.run(model, check_inference, httpclient, http, model, double, "OUTPUT0", DATA * 2)
        if "pytorch" in models:
            report.run(
                "pytorch", check_inference, httpclient, http, "pytorch", {"INPUT__0": DATA}, "OUTPUT__0", DATA * 2
            )
        if "torchvision" in models:
            report.run(
                "torchvision (nms)",
                check_inference,
                httpclient,
                http,
                "torchvision",
                {"INPUT__0": NMS_BOXES, "INPUT__1": NMS_SCORES},
                "OUTPUT__0",
                NMS_KEEP,
            )

        if "tensorrtllm" in models:
            report.run("tensorrtllm (greedy generation)", check_llm, httpclient, http)
        if "vllm" in models:
            report.run("vllm (greedy text generation)", check_vllm, http_port)

        report.run("system shared memory", check_system_shared_memory, httpclient, http)
        report.run("model control", check_model_control, httpclient, http)
        report.run("statistics", check_statistics, http)
        report.run("trace/log settings", check_settings, http)
        report.run("metrics", check_metrics, metrics_port)
    except Exception as exc:
        report.failures.append("server")
        print(f"FAIL  server: {type(exc).__name__}: {exc}")
    finally:
        grpc.close()
        http.close()
        server.terminate()
        try:
            server.wait(timeout=30)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()
        log_file.close()

    # --- In-process Python API ---------------------------------------------
    report.run("python API (tritonserver wheel)", check_python_api, install_dir, repo, workdir)

    if report.failures:
        print(f"\n{len(report.failures)} check(s) failed: {', '.join(report.failures)}")
        print_failure_context(log_path)
        print(f"model repository and server log kept in {workdir}")
        sys.exit(1)
    if args.keep:
        print(f"model repository and server log kept in {workdir}")
    else:
        shutil.rmtree(workdir)
    print("\ntritonserver OK\n")


if __name__ == "__main__":
    main()
