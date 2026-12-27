"""Dump CPU audio sampling with the official random stream and recent-token penalty.
Usage: uv run sampling.py CHECKOUT ARTIFACT OUTPUT
"""

import argparse
import ast
from pathlib import Path
import sys
from types import ModuleType
from typing import NamedTuple

import numpy as np
import torch

from pins import verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("checkout", "artifact", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    verify(args.checkout, args.artifact)
    # The CPU oracle uses the same sample specifications as the CUDA kernel, without compiling it.
    path = args.checkout / "zonos3/kernels/sample.py"
    tree = ast.parse(path.read_text(), filename=str(path))
    constants = {"AUDIO", "TEXT", "MAX_CANDIDATES", "PENALTY_CODEBOOKS", "SOFTCAP", "WINDOW"}
    tree.body = [n for n in tree.body if (isinstance(n, ast.ClassDef) and n.name == "SampleSpec") or
                 (isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and n.targets[0].id in constants)]
    module = ModuleType("zonos3.kernels.sample")
    module.NamedTuple = NamedTuple
    exec(compile(tree, str(path), "exec"), module.__dict__)
    module.sample = module.recent_push = None
    sys.modules[module.__name__] = module
    from zonos3.sampling import AUDIO_DEFAULT, Uniforms, Sampling, sample_audio_row

    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator().manual_seed(999)
    x = torch.randn(7, 10, 4098, generator=gen)
    x[:, :, 4096:] = 7
    x[:, :, :30] += 4
    np.save(args.output / "logits.npy", x.numpy())
    with (args.output / "samples.txt").open("w") as f:
        for s in (AUDIO_DEFAULT, Sampling(0, 0, 1, 2.4), Sampling(1, 0, 1, 1), Sampling(0.3, 200, 0, 1.2)):
            seed = 923
            draws = Uniforms(seed)
            print(s.temperature, s.top_k, s.top_p, s.repetition_penalty, seed, file=f)
            recent = torch.full((96, 6), -1, dtype=torch.int32)
            for i in range(111):
                force = [-1] * 10
                if i % 9 == 3:
                    force[3] = 201
                allow = [i % 4 == k % 4 for k in range(10)]
                out = sample_audio_row(x[i % len(x)], s, draws.next()[:10], force, allow, recent)
                recent = torch.cat((recent[1:], out[None, :6].int()))
                print(*force, *map(int, allow), *out.tolist(), file=f)


if __name__ == "__main__":
    main()
