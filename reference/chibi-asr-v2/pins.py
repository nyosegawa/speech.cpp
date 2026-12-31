"""The pinned files of chibi-asr-v2 0.1.0 every script in this folder reads, and the official package's recognizer on
them. The package itself is pinned by its commit in pyproject.toml.

The checkpoint is a folder of config.json and model.safetensors. The model is not released yet, so its Hugging Face
repository holds no revision to download, and each script takes the folder as an argument and checks both files against
their size and SHA-256. The release tags its files REVISION, which a converted file names as its source.
"""

import hashlib
import os

REPOSITORY = "simulacra-inc/chibi-asr-v2"
REVISION = "v0.1.0"
FILES = {
    "config.json": (47999, "e64c483d8d1b392efad0950446106d71793d047ec3d64ff2d3817873e6b05692"),
    "model.safetensors": (100061160, "e06c6874d84b1cc6345f983186f263187dae9c1038616e797f4b206873cbe7c8"),
}


def checked(folder):
    """`folder`, once both its files are the pinned ones."""
    for name, (size, sha256) in FILES.items():
        path = os.path.join(folder, name)
        if os.path.getsize(path) != size:
            raise SystemExit(f"{path} has {os.path.getsize(path)} bytes, not the pinned {size}")
        with open(path, "rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        if digest != sha256:
            raise SystemExit(f"{path} has the SHA-256 {digest}, not the pinned {sha256}")
    return folder
