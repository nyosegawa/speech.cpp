"""Load the official PyTorch CPU paths without importing the Hopper compiler. Used by dump.py and codec.py."""

import ast
import math
import sys
import types

import torch
import torch.nn.functional as F
from torch import nn


def kernels(checkout):
    # Each selected function has a PyTorch branch for CPU tensors. CUDA-only symbols stay undefined, so a
    # changed reference cannot accidentally exercise a substitute implementation.
    for file, functions in [
        ("codec_kernels", {"is_kernel_device", "write_rotary_states", "scaled_residual", "nearest_codes"}),
        ("codec_decoder_kernels", {"convnext_stack", "polyphase_resample", "fused_transformer_forward"}),
    ]:
        path = checkout / "zonos3" / "codec" / "kernels" / (file + ".py")
        module = types.ModuleType("zonos3.codec.kernels." + file)
        module.__dict__.update(torch=torch, F=F, nn=nn, math=math)
        if file == "codec_decoder_kernels":
            from zonos3.codec.kernels.codec_kernels import is_kernel_device
            module.is_kernel_device = is_kernel_device
        source = ast.parse(path.read_text(), filename=str(path))
        source.body = [n for n in source.body if (isinstance(n, ast.FunctionDef) and n.name in functions)
                       or (isinstance(n, ast.ImportFrom) and n.module == "__future__")]
        if {n.name for n in source.body if isinstance(n, ast.FunctionDef)} != functions:
            raise ValueError(f"{path}: the pinned CPU kernels have changed")
        import __future__
        exec(compile(source, str(path), "exec", flags=__future__.annotations.compiler_flag), module.__dict__)
        sys.modules[module.__name__] = module
