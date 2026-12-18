"""Runs the speaker network of a pinned Haas checkpoint (Haas-ASR's SpeakerEmbedder, ReDimNet2) on the CPU in float32 on
enrollments made from FLEURS utterances, and saves every stage the C++ port is checked against.

usage: uv run --project haas python dump_speaker.py <model> <out dir>

Each case of CASES is an enrollment cut from, or joined from, the audio.npy of Haas-ja-v1.0's FLEURS dumps under
<out dir>/Haas-ja-v1.0/, which dump.py writes; it goes to <out dir>/<model>/speaker/<case>/. The stages are those of the
official forward pass of haas_asr.embed_speaker(), recorded with hooks, in the order data flows:

  audio          the enrollment's samples, [N]
  log_mels       the front end's log-mel features, each mel bin less its mean over the frames, [mels, frames], named
                 apart from dump.py's features.npy, by which the recognizer's checks find their dumps
  stem           the stem's output after its group norm, of the frames the network keeps, a whole multiple of its
                 time stride, [C F, T]
  stage<i>_conv  stage i's two-dimensional part, its strided convolution, residual blocks and projection back to its
                 channels, flattened to one dimension, [C F, T / time stride of the stage]
  stage<i>_tcm   stage i's time context block on that, [C F, T / time stride of the stage]
  stage<i>       stage i's output, upsampled to T and group normalized, [C F, T]
  aggregated     the weighted sum of the stem's and the stages' outputs, [C F, T]
  head           the head's convolution of it, flattened, [out_channels F / frequency stride, T]
  pooled         the attentive statistics pooling's means and standard deviations, [2 out_channels F / frequency stride]
  embedding      the embedding, after the batch norm and the linear layer, [embed_dim]
  voiceprint     the embedding normalized to unit length, which embed_speaker() returns, [embed_dim]

A case marked whole_only keeps audio, log_mels, pooled, embedding and voiceprint alone, which the stages of a long
enrollment would outweigh by hundreds of megabytes: 10 s, 30 s and the longest enrollment the official code takes. The
stages of the shortest enrollment, of 1 s and of 6 s check the same arithmetic.

meta.json holds the pin, Haas-ASR's version, the utterances the case is made of and the lengths. The voiceprint is
asserted to equal what haas_asr.embed_speaker() returns, and the embedding normalized to be the voiceprint.
"""

import argparse
import importlib.metadata
import json
import os

import haas_asr
import numpy as np
import torch
from haas_asr import speaker

from pins import MODELS, restore

# Each case: the pieces of FLEURS utterances it is joined from, (utterance, first sample, end sample or None for its
# end), and whether its stages are saved. The lengths cover the official limits (0.5 s and 60 s), frame counts that are
# and are not multiples of the network's time stride, and an enrollment joined from utterances of two speakers.
CASES = {
    "min": {"pieces": [("12677001980660723842", 16000, 24000)], "whole_only": False},
    "1s": {"pieces": [("1036356791308610933", 32000, 48123)], "whole_only": False},
    "6s": {"pieces": [("12677001980660723842", 0, None)], "whole_only": False},
    "10s": {"pieces": [("1036356791308610933", 0, None)], "whole_only": True},
    "30s": {"pieces": [("2630315561484880103", 0, None), ("6799480916544934253", 0, 72123)], "whole_only": True},
    "max": {"pieces": [("2630315561484880103", 0, None), ("11435168072299453493", 0, None),
                       ("4956483043286588333", 0, None), ("13903496305700695803", 0, None),
                       ("17136622972097304011", 0, 9600)],
            "whole_only": True},
}
SOURCE = "Haas-ja-v1.0"

parser = argparse.ArgumentParser()
parser.add_argument("model", choices=sorted(name for name, pin in MODELS.items() if pin.get("environment") == "haas"))
parser.add_argument("out_dir")
args = parser.parse_args()

pin = MODELS[args.model]
model = restore(pin)
if not getattr(model, "has_speaker_condition", False):
    raise SystemExit(f"{args.model} has no speaker network")
net = model.speaker_embedder.net
backbone = net.backbone
rate = int(model.cfg.preprocessor.sample_rate)
assert rate == haas_asr.audio.SAMPLE_RATE

saved = {}


def keep(name, squeeze=True):
    def hook(module, inputs, output):
        saved[name] = (output[0] if squeeze else output).detach().float().numpy().copy()

    return hook


hooks = [net.spec.register_forward_hook(keep("log_mels")),
         backbone.stem_gnorm.register_forward_hook(keep("stem")),
         backbone.fin_wght1d.register_forward_hook(keep("aggregated")),
         backbone.head.register_forward_hook(keep("head")),
         net.pool.register_forward_hook(keep("pooled")),
         net.linear.register_forward_hook(keep("embedding"))]
for i in range(backbone.num_stages):
    stage = getattr(backbone, f"stage{i}")
    hooks.append(stage.register_forward_hook(keep(f"stage{i}")))
    # A stage without dual aggregation: ..., to1d, TimeContextBlock1d, Upsample, GroupNorm.
    names = [type(m).__name__ for m in stage]
    assert names[-4:] == ["to1d", "TimeContextBlock1d", "Upsample", "GroupNorm"], names
    hooks.append(stage[-4].register_forward_hook(keep(f"stage{i}_conv")))
    hooks.append(stage[-3].register_forward_hook(keep(f"stage{i}_tcm")))

for case, spec in CASES.items():
    parts = []
    for utterance, begin, end in spec["pieces"]:
        audio = np.load(os.path.join(args.out_dir, SOURCE, utterance, "audio.npy"))
        parts.append(audio[begin:end])
    audio = np.concatenate(parts).astype(np.float32)
    saved.clear()
    voiceprint = haas_asr.embed_speaker(model, audio)
    assert voiceprint.dtype == torch.float32
    e = torch.from_numpy(saved["embedding"])
    assert torch.equal(e / e.norm(dim=-1, keepdim=True).clamp_min(1e-9), voiceprint)
    saved["voiceprint"] = voiceprint.numpy()
    saved["audio"] = audio
    # The head's [out_channels, F, T] as the pooling flattens it.
    saved["head"] = saved["head"].reshape(-1, saved["head"].shape[-1])

    out = os.path.join(args.out_dir, args.model, "speaker", case)
    os.makedirs(out, exist_ok=True)
    whole = {"audio", "log_mels", "pooled", "embedding", "voiceprint"}
    for name, value in saved.items():
        if spec["whole_only"] and name not in whole:
            continue
        np.save(os.path.join(out, name + ".npy"), np.ascontiguousarray(value, dtype=np.float32))
    frames = saved["log_mels"].shape[1]
    meta = {
        "model": pin,
        "haas_asr": importlib.metadata.version("haas-asr"),
        "source": SOURCE,
        "pieces": [{"utterance": u, "begin": b, "end": b + len(p)} for (u, b, _), p in zip(spec["pieces"], parts)],
        "samples": len(audio),
        "seconds": len(audio) / rate,
        "frames": frames,
        "kept_frames": frames // backbone.time_stride * backbone.time_stride,
        "whole_only": spec["whole_only"],
        "limits_seconds": [speaker.MIN_ENROLLMENT_SECONDS, speaker.MAX_ENROLLMENT_SECONDS],
    }
    json.dump(meta, open(os.path.join(out, "meta.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps({k: meta[k] for k in ("samples", "seconds", "frames", "kept_frames")} | {"case": case}))

for h in hooks:
    h.remove()
