"""The pinned checkpoints every script in this folder runs, the version of NeMo their environment pins, and the
constants of Haas-ASR's code that its code holds as literals alone.

A checkpoint runs in the environment its pin names: pyproject.toml's here, or haas/pyproject.toml's for Haas, whose
model classes and Kimi Delta Attention are Haas-ASR's (`uv run --project haas python dump.py ...`).
"""

import hashlib
import importlib.metadata
import importlib.util
import math
import os

import torch
from huggingface_hub import hf_hub_download
from nemo.collections.asr.models import ASRModel

NEMO = importlib.metadata.version("nemo-toolkit")
# The environment the scripts run in: haas/'s, the one that holds Haas-ASR, or this folder's.
ENVIRONMENT = "haas" if importlib.util.find_spec("haas_asr") else None
# The checkpoints that transcribe() runs whole, which dump.py dumps.
MODELS = {
    "parakeet-tdt_ctc-0.6b-ja": {
        "repository": "nvidia/parakeet-tdt_ctc-0.6b-ja",
        "revision": "44edb27eea9317daf89333e75eb830db4b1cc298",
        "file": "parakeet-tdt_ctc-0.6b-ja.nemo",
        "size": 2490951680,
        "sha256": "a2ed2aab9c82cce4e9b699dca669184d7525c7b5e1eb8c3f7b789421bc3637e8",
    },
    "parakeet-tdt_ctc-0.6b-ja-dialogue": {
        "repository": "dena-ai/parakeet-tdt_ctc-0.6b-ja-dialogue",
        "revision": "839ce2508439c6865394a18f0e0899eec925fe3d",
        "file": "parakeet-tdt_ctc-0.6b-ja-dialogue.nemo",
        "size": 2490972160,
        "sha256": "66a2c8fc6781e9a4564097b83056a6516bfb951af7f7f198c4399b6c737fe635",
    },
    "parakeet-tdt-0.6b-v3": {
        "repository": "nvidia/parakeet-tdt-0.6b-v3",
        "revision": "541d1f99c6b0c3cd0b11a95167540bb8edefd82b",
        "file": "parakeet-tdt-0.6b-v3.nemo",
        "size": 2509332480,
        "sha256": "3cbdc85877e668ca7b82d0d56770eb1fac76691f55d6b97545e8d61ca588d10d",
    },
    "reazonspeech-nemo-v2": {
        "repository": "reazon-research/reazonspeech-nemo-v2",
        "revision": "33693408be76b7cba9fd4a7546a0a8772430211b",
        "file": "reazonspeech-nemo-v2.nemo",
        "size": 2477946880,
        "sha256": "d196d43ad03466ca88beeda4bf5fafb07bab7202d4b663b8e4f12cb0a4381fae",
        # The model card runs the model through ReazonSpeech's package, whose transcribe() pads the audio with zeros on
        # either side before NeMo's transcribe() hears it: PAD_SECONDS of pkg/nemo-asr/src/decode.py at
        # reazon-research/ReazonSpeech 2d4d4762e7ee294ac8e47a177ac2e9b0e8d0d43f. dump.py pads so too.
        "edge_silence_seconds": 0.5,
    },
    "Haas-ja-v1.0": {
        "repository": "third-intelligence/Haas-ja-v1.0",
        "revision": "660728d39019e5e065046154beca44ac9a66a540",
        "file": "Haas-ja-v1.0.nemo",
        "size": 1232384000,
        "sha256": "c6ed38698300a371a86eadab4b56d5458f47623f7fc4a5f1e938b5adbe8458aa",
        "environment": "haas",
    },
    "Haas-ja-v1.0-dialogue": {
        "repository": "dena-ai/Haas-ja-v1.0-dialogue",
        "revision": "8722f3f855b2d6a1327d46c2d8d3dfaa842b5890",
        "file": "Haas-ja-v1.0-dialogue.nemo",
        "size": 2464122880,
        "sha256": "c03ff845976a8eb31f5ee6a653dd5f2cf471d4f416730b59c2c2d249820b337d",
        "environment": "haas",
    },
    "Haas-ja-v1.5": {
        "repository": "third-intelligence/Haas-ja-v1.5",
        "revision": "faed245a74b5757815076e6b4b9d4314f400b69a",
        "file": "Haas-ja-v1.5.nemo",
        "size": 1285447680,
        "sha256": "1c1f202b7d832883c6e12e4866ef90cf3d4c1e30a46ce4f0a4616b5b7c81289d",
        "environment": "haas",
    },
    "KLab-ASR-v1.0": {
        "repository": "TUT-SLP-lab/KLab-ASR-v1.0",
        "revision": "558b8782878e52f3405bbf4347846ad752acf875",
        "file": "KLab-ASR-v1.0.nemo",
        "size": 2451927040,
        "sha256": "c52628817857a2106a3380d518a925f6d2173cdd1d2a225307f3a5d840d52cd8",
    },
}
# The cache-aware streaming checkpoints, which dump_streaming.py runs chunk by chunk; dump.py runs the others whole.
STREAMING_MODELS = {
    "nemotron-3.5-asr-streaming-0.6b": {
        "repository": "nvidia/nemotron-3.5-asr-streaming-0.6b",
        "revision": "ea30d66debe3740a08b573244286791d423d6b3e",
        "file": "nemotron-3.5-asr-streaming-0.6b.nemo",
        "size": 2368284501,
        "sha256": "210214ed94039bf6bfbb9a047c7fa289628db75b103e2bf6381fa78285436a74",
    },
    "nemotron-3.5-asr-streaming-0.6b-ja-dialogue": {
        "repository": "dena-ai/nemotron-3.5-asr-streaming-0.6b-ja-dialogue",
        "revision": "066a05795cf1286cf4ecb14a0bc9d449c1390ea9",
        "file": "nemotron-3.5-asr-streaming-0.6b-ja-dialogue.nemo",
        "size": 2553047040,
        "sha256": "a1c2e63cf94f00b70f93957f574c5a80cc01fa8d1d44903c68818331538cdff6",
    },
}

# The chunks in encoder frames of 80 ms each streaming checkpoint's model card lists: 80, 160, 320, 560 and 1120 ms in
# NVIDIA's, whose att_context_size lists all of them but 160 ms, for which NeMo only warns that it was not trained, and
# all of them but 160 ms in DeNA's, which was trained on the others.
CHUNK_FRAMES = {"nemotron-3.5-asr-streaming-0.6b": [1, 2, 4, 7, 14], "nemotron-3.5-asr-streaming-0.6b-ja-dialogue": [1, 4, 7, 14]}


def checkpoint(pin):
    """The local path of a pinned .nemo checkpoint, downloaded on first use and checked against its pin."""
    path = hf_hub_download(pin["repository"], pin["file"], revision=pin["revision"])
    size = os.path.getsize(path)
    if size != pin["size"]:
        raise SystemExit(f"{path} has {size} bytes, not the pinned {pin['size']}")
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            digest.update(block)
    if digest.hexdigest() != pin["sha256"]:
        raise SystemExit(f"{path} has the SHA-256 {digest.hexdigest()}, not the pinned {pin['sha256']}")
    return path


def restore(pin):
    """The official model of a pinned checkpoint, on the CPU in float32 and in evaluation.

    Haas loads through Haas-ASR's load_model() with its PyTorch Kimi Delta Attention, the layer the package runs on a
    CPU, which computes the recurrence step by step in float32 as fla's fused_recurrent_kda() does on a CUDA GPU.
    """
    if pin.get("environment") != ENVIRONMENT:
        where = "the environment of haas/ (uv run --project haas)" if pin.get("environment") else "this folder's environment"
        raise SystemExit(f"{pin['repository']} runs in {where}")
    torch.set_grad_enabled(False)
    if ENVIRONMENT == "haas":
        import haas_asr

        return haas_asr.load_model(checkpoint(pin), device="cpu", dtype=torch.float32, kda_backend="torch").float().eval()
    return ASRModel.restore_from(checkpoint(pin), map_location="cpu").float().eval()


def default_alpha_settings():
    """The constants of Haas-ASR's default_alpha() (haas_asr/vocabulary.py), the alpha of a vocabulary whose caller gives
    none, which are literals of the function: the alpha of at most alpha_words words, falling with the logarithm of the
    words to least_alpha at least_alpha_words and beyond, rounded half up to alpha_decimals decimals. They are asserted to
    give default_alpha()'s value for every number of words up to 10000, computed as the C++ computes it from them."""
    from haas_asr.vocabulary import default_alpha

    s = {"alpha": 2.0, "alpha_words": 20, "least_alpha": 1.25, "least_alpha_words": 500, "alpha_decimals": 2}

    def computed(words):
        if words <= s["alpha_words"]:
            return s["alpha"]
        t = math.log(words / s["alpha_words"]) / math.log(s["least_alpha_words"] / s["alpha_words"])
        raw = max(s["least_alpha"], s["alpha"] - (s["alpha"] - s["least_alpha"]) * min(t, 1.0))
        scale = 10.0 ** s["alpha_decimals"]
        return math.floor(raw * scale + 0.5) / scale

    assert all(computed(words) == default_alpha(words) for words in range(10001))
    return s
