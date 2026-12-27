"""Verify the native files used to reproduce the input stages. Usage: python pins.py CHECKOUT ARTIFACT"""

import hashlib
from pathlib import Path
import subprocess
import sys

REPO = "Zyphra/ZONOS3-Small"
REVISION = "39209811e793187767dc8cd633aee2314c5b44ae"
CODE = "afdf4d000d1423b11fca777fa0a9ed2958ef740c"
FILES = {
    "config.json": (4400, "ccbc5366c5fbaa0d576da37acb229890c6a5ab6df33f8f2f6fa79811a5cfdfee"),
    "tokenizer.json": (3036237, "f0f1e9302ab55ce285973fa7a6da08ac993a64900bdf7156e4eb685add8b3705"),
    "wave_encoder.safetensors": (434546944, "59e3e9aeb0978e8eed388aabc32d673c6d8481ab62c2bc67258fce3bcebc9897"),
    "refcomp.safetensors": (565619552, "93b39480106cb6f61f00534dc0a81f2cbbdb840f7b07807cae4d7d5cd1ca7509"),
}


def verify(checkout, artifact, *, dense=False, codec=False):
    revision = subprocess.check_output(["git", "-C", checkout, "rev-parse", "HEAD"], text=True).strip()
    if revision != CODE or subprocess.check_output(["git", "-C", checkout, "status", "--porcelain", "--", "zonos3"]):
        raise ValueError(f"{checkout}: use an unmodified checkout of {REPO} at {CODE}")
    files = FILES.copy()
    if codec:
        files["codec_decoder.safetensors"] = (2068482408, "fc8b916bd804883220e50869bb0ae53c651e8a594abcb4d1e69abf8303bd9d63")
    if dense:
        files["lm_dense.safetensors"] = (3968405376, "b888f9bf12401d7739606c40b887c3cd3b5b20736b7e7b5b0cb85b46da963a59")
    for name, (size, sha) in files.items():
        path = Path(artifact) / name
        with path.open("rb") as f:
            if path.stat().st_size != size or hashlib.file_digest(f, "sha256").hexdigest() != sha:
                raise ValueError(f"{path}: use zonos3/{name} of {REPO} at {REVISION}")
    sys.path.insert(0, str(Path(checkout).resolve()))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    verify(*sys.argv[1:])
