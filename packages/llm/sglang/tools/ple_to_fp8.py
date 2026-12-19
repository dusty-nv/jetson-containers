#!/usr/bin/env python3
"""Derive a checkpoint whose Qwen4 n-gram (PLE) table is fp8 instead of bf16.

    ple_to_fp8.py <source snapshot dir> <output dir>

The table goes from 38.1 to 19.1 GiB, which lets it stay in RAM on a 64 GB Orin
(sglang serve --ple-offload-backend pinned). All other files are relative symlinks
to the source checkpoint, so keep the source.

SGLang reads fp8 tables as `fp8 value * weight_scale`, with one scale for the table.
The scale is the power of two that maps the largest value just under the fp8 maximum.
"""
import json
import math
import os
import re
import sys

import torch
from safetensors import safe_open
from safetensors.torch import save_file

FP8 = torch.float8_e4m3fn
FP8_MAX = 448.0
SHARD = re.compile(r"\.ngram_embedding\.shard_\d+\.weight$")
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def main(src, out):
    src, out = os.path.realpath(src), os.path.realpath(out)
    index = json.load(open(f"{src}/model.safetensors.index.json"))
    wmap = index["weight_map"]
    shards = {k: f for k, f in wmap.items() if SHARD.search(k)}
    files = sorted(set(shards.values()))
    if not shards:
        sys.exit("no n-gram table shards in this checkpoint")
    prefixes = {k[: k.index(".shard_")] for k in shards}
    if len(prefixes) != 1:
        sys.exit(f"expected one n-gram table, found {sorted(prefixes)}")
    for f in files:
        if any(k not in shards for k, v in wmap.items() if v == f):
            sys.exit(f"{f} also holds other tensors")
    os.makedirs(out)  # refuses to overwrite

    peak = 0.0
    for f in files:
        with safe_open(f"{src}/{f}", "pt") as h:
            for k in h.keys():
                t = h.get_tensor(k).to(DEV)
                if t.dtype != torch.bfloat16 or not torch.isfinite(t).all():
                    sys.exit(f"{k}: expected finite bf16 values, got {t.dtype}")
                peak = max(peak, t.abs().max().item())
    scale = 2.0 ** math.ceil(math.log2(peak / FP8_MAX))
    print(f"{len(shards)} shards, max |value| {peak:.6g}, scale {scale:.6g}", flush=True)

    err = ref = 0.0
    worst = 1.0
    size_delta = 0
    for i, f in enumerate(files):
        new = {}
        with safe_open(f"{src}/{f}", "pt") as h:
            for k in h.keys():
                t = h.get_tensor(k).to(DEV)
                q = (t.float() / scale).to(FP8)
                back, t = q.float() * scale, t.float()
                err += (back - t).square().sum().double().item()
                ref += t.square().sum().double().item()
                cos = torch.cosine_similarity(back, t, dim=1)
                cos = cos[t.abs().amax(1) > 0]
                if cos.numel():
                    worst = min(worst, cos.min().item())
                size_delta += q.numel()
                new[k] = q.cpu()
        if i == 0:
            name = f"{prefixes.copy().pop()}.weight_scale"
            new[name] = torch.tensor([scale], dtype=torch.bfloat16)
            wmap[name] = f
        save_file(new, f"{out}/{f}", metadata={"format": "pt"})
        print(f"{i + 1}/{len(files)} {f}", flush=True)
    print(f"relative rms error {math.sqrt(err / ref):.4%}, worst row cosine {worst:.6f}")

    if "total_size" in index.get("metadata", {}):
        index["metadata"]["total_size"] += 2 - size_delta
    json.dump(index, open(f"{out}/model.safetensors.index.json", "w"), indent=2)
    config = json.load(open(f"{src}/config.json"))
    config["text_config"]["ple_embedding_dtype"] = "float8_e4m3fn"
    json.dump(config, open(f"{out}/config.json", "w"), indent=2)
    for name in os.listdir(src):
        if not os.path.lexists(f"{out}/{name}"):
            os.symlink(os.path.relpath(f"{src}/{name}", out), f"{out}/{name}")

    st = os.stat(os.path.dirname(out))
    for path in [out, *(f"{out}/{n}" for n in os.listdir(out))]:
        os.chown(path, st.st_uid, st.st_gid, follow_symlinks=False)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])
