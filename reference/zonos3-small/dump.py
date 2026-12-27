"""Run Zyphra's CPU input stages for a voice and a transcription.
Usage: uv run dump.py CHECKOUT ARTIFACT OUTPUT [--audio FILE]
CHECKOUT is the pinned Git checkout. ARTIFACT is the checkpoint's native zonos3/ folder.
The GGUF holds only the check's F32 inputs and weights. It is not a speech model.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from gguf import GGUFWriter
from safetensors.torch import load_file

from cpu import kernels
from pins import CODE, REVISION, verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--audio", type=Path)
    args = parser.parse_args()
    verify(args.checkout, args.artifact)
    kernels(args.checkout)
    from zonos3.audio import resample
    from zonos3.config import ModelConfig
    from zonos3.refcomp import refcomp_rows
    from zonos3.wave_encoder import load_wave_encoder, LAYER_NORM_EPSILON, ROTATION_PERIOD

    torch.set_num_threads(4)
    m = ModelConfig.from_params(json.loads((args.artifact / "config.json").read_text())["model"])
    wave = load_wave_encoder(args.artifact / "wave_encoder.safetensors", "cpu")
    weights = load_file(args.artifact / "refcomp.safetensors")
    dest = args.output
    dest.mkdir(parents=True, exist_ok=True)
    if args.audio:
        samples, rate = sf.read(args.audio, dtype="float32", always_2d=True)
        pcm = resample(torch.from_numpy(samples.mean(axis=1)), rate, wave.sample_rate)
    else:
        # An incomplete final frame and an odd frame count exercise padding in both groupings.
        t = torch.arange(18 * wave.frame_samples + 117) / wave.sample_rate
        pcm = 0.2 * torch.sin(2 * torch.pi * t * (120 + 375 * t))
    if not 0 < len(pcm) <= 240 * wave.sample_rate or not torch.isfinite(pcm).all():
        raise ValueError("use finite audio of more than zero and at most 240 seconds")
    np.save(dest / "audio.npy", pcm.numpy())
    meta = dict(checkpoint=REVISION, code=CODE, samples=len(pcm), sample_rate=wave.sample_rate,
                audio=str(args.audio) if args.audio else "chirp", tts=m.refcomp_x_tts, asr=m.x_user)
    (dest / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")

    writer = GGUFWriter(dest / "input.gguf", "zonos3-small-input")
    writer.add_uint32("speech.layout", 1)
    writer.add_float32("wave.eps", LAYER_NORM_EPSILON)
    writer.add_float32("wave.period", ROTATION_PERIOD)
    writer.add_float32("ref.eps", m.norm_eps)
    writer.add_float32("ref.period", m.rope_theta)
    writer.add_uint32("ref.tts", m.refcomp_x_tts)
    writer.add_uint32("ref.asr", m.x_user)
    writer.add_uint32("ref.width", m.refcomp_x)
    writer.add_tensor("wave.sinc", wave.resample_kernel[:, 0].contiguous().numpy())
    hooks = []
    for i, name in enumerate(wave.stage_names):
        stage = wave.encoder[name]
        prefix = f"wave.{i}."
        writer.add_uint32(prefix + "context", stage.layers[0].context)
        writer.add_uint32(prefix + "lookahead", stage.layers[0].lookahead)
        for key, tensor in stage.state_dict().items():
            writer.add_tensor(prefix + key, tensor.contiguous().numpy())

        def save_stage(module, inputs, output, i=i):
            np.save(dest / f"wave-{i}.npy", output.numpy())
            if i == 0:
                np.save(dest / "patches.npy", inputs[0].numpy())
        hooks.append(stage.register_forward_hook(save_stage))
    for key, tensor in weights.items():
        if not key.startswith("deq."):
            writer.add_tensor("ref." + key, tensor.float().contiguous().numpy())
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    with torch.inference_mode():
        latents = wave.encode(pcm)
        for hook in hooks:
            hook.remove()
        for task, group in [("tts", m.refcomp_x_tts), ("asr", m.x_user)]:
            rows = refcomp_rows(weights, [(latents, group)], m, "cpu", torch.float32)
            np.save(dest / f"{task}.npy", rows.numpy())
            print(f"{task}: {latents.shape[0]} frames, {rows.shape[0]} rows")


if __name__ == "__main__":
    main()
