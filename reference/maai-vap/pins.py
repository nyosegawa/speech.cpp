"""Fetch and verify the files used by one MaAI v3 checkpoint.

Usage: uv run python pins.py ROOT MODEL [--stream]
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys
from types import ModuleType
from urllib.request import urlopen
import shutil

REV = "4d7077e01471329ef508ce8398ce210817b23149"
FILES = json.loads(Path(__file__).with_name("files.json").read_text())
MODELS = {Path(k).stem: k for k in FILES if "/vap_v3_" in k}
CPC = "60k_epoch4-d0f474de.pt"
VOX = "mistralai/Voxtral-Mini-4B-Realtime-2602"
MIMI = "maai-kyoto/continuous-mimi-onnx/continuous_mimi_alllayers_b2_fp32"


def fetch(path, url, size, sha):
    def verify(file):
        with file.open("rb") as fp:
            if file.stat().st_size != size or hashlib.file_digest(fp, "sha256").hexdigest() != sha:
                raise ValueError(f"{file} does not match {url}. Remove it and download again.")
    if path.is_file():
        verify(path)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".part")
        with urlopen(url, timeout=120) as src, tmp.open("wb") as dst:
            shutil.copyfileobj(src, dst)
        verify(tmp)
        tmp.replace(path)
    return path


def assets(name, stream):
    yield MODELS[name]
    if "_small_" in name:
        yield CPC
    elif "_large_" in name:
        for f in ("config.json", "model.safetensors", "generation_config.json"):
            yield f"{VOX}/{f}"
    else:
        if stream:
            for ext in (".json", ".onnx"):
                yield MIMI + ext
        else:
            yield "kyutai/mimi/config.json"
            yield "kyutai/mimi/model.safetensors"
        if "_mediump_" in name:
            n = "nemotron-speech-streaming-en-0.6b" if name.endswith("_en") else "nemotron-3.5-asr-streaming-0.6b"
            folder = "maai-kyoto/nemotron-streaming-onnx/" + n
            yield folder + "/ring_state.pt"
            if stream:
                yield folder + "/ring_nb8.onnx"
                yield folder + "/ring_nb8.onnx.data"
            else:
                yield f"nvidia/{n}/model.safetensors"


def prepare(root, name, stream=False):
    for key in assets(name, stream):
        if key == CPC:
            fetch(root / key, "https://dl.fbaipublicfiles.com/librilight/CPC_checkpoints/" + CPC, 7379446,
                  "d0f474de968c7243c20f43dee1626681618f2f150d3e638e82b79e22563b17f1")
        else:
            rev, size, sha = FILES[key]
            owner, repo, f = key.split("/", 2)
            fetch(root / key, f"https://huggingface.co/{owner}/{repo}/resolve/{rev}/{f}", size, sha)
    return root / MODELS[name]


def official(source):
    import subprocess
    if subprocess.check_output(["git", "-C", source, "rev-parse", "HEAD"], text=True).strip() != REV:
        raise ValueError(f"Check out MaAI at {REV}")
    # Only import inference modules. The desktop package also imports Qt and microphone drivers.
    package = ModuleType("maai")
    package.__path__ = [str(source / "src/maai")]
    sys.modules["maai"] = package
    from maai.models import vap_v3
    return vap_v3


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("name", choices=MODELS)
    parser.add_argument("--stream", action="store_true")
    args = parser.parse_args()
    print(prepare(args.root, args.name, args.stream))
