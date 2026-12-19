#!/usr/bin/env python3
import torch
import sgl_kernel

print(f"sgl-kernel version: {sgl_kernel.__version__}")

# importing works even without code for this GPU, so run a kernel
x = torch.randn(64, 256, device='cuda')
y = sgl_kernel.silu_and_mul(x)
a, b = x.chunk(2, dim=-1)
assert torch.allclose(y, torch.nn.functional.silu(a) * b, atol=1e-4)

print('sgl-kernel OK')
