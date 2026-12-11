"""The pinned files of Kanaria v1.0 every script in this folder reads: the FP32 ONNX models, their vocabulary and
description, and the model card's Python example, which is the official implementation the dumps run.

Each file is downloaded on first use from the commit of the repository's tag v1.0, which the model card's commands
name, and checked against its size and SHA-256 (model.json's for the models and the vocabulary).
"""

import hashlib
import importlib.util
import os

from huggingface_hub import hf_hub_download

REPOSITORY = "Parakeet-Inc/kanaria"
# The commit of the tag v1.0.
REVISION = "fcacf1edea2ba8d3446a0bf5968a8c6e721dca7d"
FILES = {
    "encoder": ("onnx/v1_0/encoder.onnx", 1031438346, "423067bc6402049ef88d61e3131940fc4024e103fd23491db249660bda2d5364"),
    "decoder": ("onnx/v1_0/decoder.onnx", 11796276, "c707b1ec5a984187731492ffe7fdcf71d07c3100d00994df95407dd0814b456b"),
    "joiner": ("onnx/v1_0/joiner.onnx", 10748942, "d5adbd7cc44de800307c89b55dfc3f6aa7888b071c553e367618c563d5f9071e"),
    "tokens": ("onnx/v1_0/tokens.txt", 45861, "591d1ef10411dda0bda1d01c3d7f17d3e6b9bdf4127b617186fae724fd1ba254"),
    "description": ("onnx/v1_0/model.json", 4044, "5e3a9e0a4844cd766e5494948716eea51bfeaaf4aeeb7befc33bcc0bbad20fec"),
    "example": ("examples/v1_0/python/recognize.py", 3427, "2ba79b23b2e8f443e64eab7290669df8a60bdf7425e82083783fa3f90db3d696"),
}


def path(name):
    """The local path of the pinned file `name`, downloaded on first use and checked against its pin."""
    file, size, sha256 = FILES[name]
    local = hf_hub_download(REPOSITORY, file, revision=REVISION)
    if os.path.getsize(local) != size:
        raise SystemExit(f"{local} has {os.path.getsize(local)} bytes, not the pinned {size}")
    digest = hashlib.sha256()
    with open(local, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            digest.update(block)
    if digest.hexdigest() != sha256:
        raise SystemExit(f"{local} has the SHA-256 {digest.hexdigest()}, not the pinned {sha256}")
    return local


def example():
    """The model card's recognize.py as a module, whose audio_features(), session() and recognize() the dumps call."""
    spec = importlib.util.spec_from_file_location("kanaria_recognize", path("example"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
