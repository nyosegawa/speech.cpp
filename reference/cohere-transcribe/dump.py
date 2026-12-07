"""Runs Cohere Transcribe 2.0 through transformers' own implementation on the CPU in float32 and dumps each stage.

usage: uv run python dump.py <cohere-transcribe-2.0|cohere-transcribe-2.0-nano> [case ...]

Writes out/<model>/<case>/ for each case of CASES (all of them when none is named): meta.json with the request, the
chunks the feature extractor cut and the text, and for the audio and each chunk k:

- audio.npy: the request's audio, mono float32 at 16 kHz, and text.txt, the text decode() gives;
- chunk<k>.noise.npy: the dither's normal draws for the chunk, torch.randn() seeded with its length;
- chunk<k>.features.npy [frames, mels]: the log-mel features of the chunk, its padding frames dropped;
- chunk<k>.subsampled.npy [frames', d_model], chunk<k>.layer<l>.npy for the layers of LAYERS, chunk<k>.encoded.npy
  (after the final norm) and chunk<k>.bridged.npy (projected to the decoder's width): the encoder's stages, its
  padding frames dropped;
- chunk<k>.ids.npy: the decoder's prompt and the ids generate() wrote after it, the end token included;
- chunk<k>.logits.npy [steps, vocab]: the logits of each id written, teacher-forced on the prompt and the ids before it.

The official entry point runs once, processor.apply_transcription_request() and model.generate() as the model card
calls them, with the stages captured by hooks; the logits are computed again from the captured encoder output and
checked to give the same ids.
"""

import json
import os
import sys

import numpy as np
import soundfile as sf
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

from pins import MODELS, snapshot

HERE = os.path.dirname(os.path.abspath(__file__))

# The FLEURS test clips of each checkpoint's tests folder; a long case joins several of them, each after the one before,
# past the 30 s from which the feature extractor cuts the audio into chunks.
CLIP = {
    "ja1": "ja_jp-1744__row_000641.wav",
    "ja2": "ja_jp-1961__row_000592.wav",
    "en1": "en_us-1671__row_000110.wav",
    "en2": "en_us-1852__row_000300.wav",
}
CASES = {
    "ja": {"clips": ["ja1"], "language": "ja", "transcript_mode": "verbatim"},
    "ja-auto": {"clips": ["ja2"], "language": None, "transcript_mode": "verbatim"},
    "en-clean": {"clips": ["en2"], "language": "en", "transcript_mode": "clean"},
    "ja-long": {"clips": ["ja1", "ja2", "ja1", "ja2"], "language": "ja", "transcript_mode": "verbatim"},
    "ja-long-auto": {"clips": ["ja2", "ja1", "ja2"], "language": None, "transcript_mode": "verbatim"},
    "en-long": {"clips": ["en1", "en2", "en1"], "language": "en", "transcript_mode": "verbatim"},
}

torch.manual_seed(0)
torch.set_grad_enabled(False)

name = sys.argv[1]
pin = MODELS[name]
folder = snapshot(pin)
processor = AutoProcessor.from_pretrained(folder)
model = AutoModelForSpeechSeq2Seq.from_pretrained(folder, dtype=torch.float32, attn_implementation="sdpa").eval()
encoder = model.model.encoder
layers = encoder.config.num_hidden_layers
LAYERS = [0, layers // 2 - 1, layers - 1]


def clip(key):
    samples, rate = sf.read(os.path.join(folder, "tests", "audio", CLIP[key]), dtype="float32")
    assert rate == 16000 and samples.ndim == 1
    return samples


captured = {}


def keep(key):
    def hook(module, inputs, output):
        captured[key] = (output[0] if isinstance(output, tuple) else output).detach().clone()
    return hook


encoder.subsampler.register_forward_hook(keep("subsampled"))
for l in LAYERS:
    encoder.layers[l].register_forward_hook(keep(f"layer{l}"))
encoder.out_norm.register_forward_hook(keep("encoded"))
model.model.multi_modal_projector.register_forward_hook(keep("bridged"))

for case in sys.argv[2:] or CASES:
    spec = CASES[case]
    out = os.path.join(HERE, "out", name, case)
    os.makedirs(out, exist_ok=True)
    samples = np.concatenate([clip(key) for key in spec["clips"]])
    inputs = processor.apply_transcription_request(samples, language=spec["language"], transcript_mode=spec["transcript_mode"])
    chunk_index = inputs["audio_chunk_index"]
    captured.clear()
    generated = model.generate(**inputs)
    text = processor.decode(generated, skip_special_tokens=True, audio_chunk_index=chunk_index)[0]
    chunk_texts = processor.decode(generated, skip_special_tokens=True)
    np.save(os.path.join(out, "audio.npy"), samples)
    with open(os.path.join(out, "text.txt"), "w", encoding="utf-8") as f:
        f.write(text)

    feature_frames = inputs["attention_mask"].sum(-1).tolist()
    encoded_frames = model.model.encoder._get_subsampling_output_length(inputs["attention_mask"].sum(-1)).tolist()
    prompt = inputs["decoder_input_ids"]
    # The teacher-forced passes below run the projector again, which the hooks would capture.
    stages = dict(captured)
    chunk_lengths = [len(c) for c in processor.feature_extractor._split_audio_chunks_energy(torch.from_numpy(samples))] \
        if len(chunk_index) > 1 else [len(samples)]
    chunks = []
    for k in range(len(chunk_index)):
        f, e = feature_frames[k], encoded_frames[k]
        np.save(os.path.join(out, f"chunk{k}.features.npy"), inputs["input_features"][k, :f].numpy())
        # The dither's normal draws, which _apply_dither() seeds with the chunk's length.
        n = chunk_lengths[k]
        np.save(os.path.join(out, f"chunk{k}.noise.npy"), torch.randn(n, generator=torch.Generator().manual_seed(n)).numpy())
        for key in ["subsampled"] + [f"layer{l}" for l in LAYERS] + ["encoded", "bridged"]:
            np.save(os.path.join(out, f"chunk{k}.{key}.npy"), stages[key][k, :e].numpy())
        ids = generated[k].tolist()
        # generate() pads a finished row with the pad token after its end token until every row ends.
        end = ids.index(model.config.eos_token_id) + 1 if model.config.eos_token_id in ids else len(ids)
        ids = ids[:end]
        np.save(os.path.join(out, f"chunk{k}.ids.npy"), np.array(ids, dtype=np.int32))
        # The logits of each id written, teacher-forced on the chunk's own frames, which give the ids generate() wrote.
        n_prompt = prompt.shape[1]
        logits = model(
            encoder_outputs=(stages["encoded"][k:k + 1, :e],),
            attention_mask=None,
            decoder_input_ids=torch.tensor([ids[:-1]]),
        ).logits[0, n_prompt - 1:]
        assert logits.argmax(-1).tolist() == ids[n_prompt:], f"{case} chunk {k}: the teacher-forced logits give other ids"
        np.save(os.path.join(out, f"chunk{k}.logits.npy"), logits.numpy())
        chunks.append({"feature_frames": f, "encoded_frames": e, "prompt": prompt[k].tolist(), "text": chunk_texts[k],
                       "samples": None})
    # The feature extractor's chunks as sample ranges, computed as it computes them.
    extractor = processor.feature_extractor
    if len(chunk_index) > 1:
        cut = extractor._split_audio_chunks_energy(torch.from_numpy(samples))
        starts = np.cumsum([0] + [len(c) for c in cut])
        for k in range(len(chunks)):
            chunks[k]["samples"] = [int(starts[k]), int(starts[k + 1])]
    else:
        chunks[0]["samples"] = [0, len(samples)]
    meta = {"model": name, "repository": pin["repository"], "revision": pin["revision"], "case": case,
            "language": spec["language"], "transcript_mode": spec["transcript_mode"], "clips": [CLIP[k] for k in spec["clips"]],
            "sample_rate": 16000, "samples": len(samples), "layers": LAYERS, "chunks": chunks, "text": text}
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    print(case, len(samples) / 16000, "s,", len(chunks), "chunks:", text)
