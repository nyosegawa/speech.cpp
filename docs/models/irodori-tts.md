# Irodori-TTS

Aratako's Irodori-TTS models speak Japanese in the voice of a reference recording, or in a voice described in words, a
sentence at a time.

| Name | Upstream | Languages | File |
|---|---|---|---|
| `irodori-tts-mf` | [Aratako/Irodori-TTS-v4.1-Small-MF](https://huggingface.co/Aratako/Irodori-TTS-v4.1-Small-MF) | Japanese | `Irodori-TTS-866M-MF-v4.1-F16.gguf`, 1.92 GB |
| `irodori-tts` | [Aratako/Irodori-TTS-v4.1-Small](https://huggingface.co/Aratako/Irodori-TTS-v4.1-Small) | Japanese | `Irodori-TTS-859M-v4.1-F16.gguf`, 1.91 GB |
| `irodori-tts-large` | [Aratako/Irodori-TTS-v4-Large](https://huggingface.co/Aratako/Irodori-TTS-v4-Large) | Japanese | `Irodori-TTS-3.4B-v4-Q8_0.gguf`, 3.88 GB |

`irodori-tts-large`, whose text encoder is Google's T5Gemma 2, is under the
[Gemma Terms of Use](https://ai.google.dev/gemma/terms); the others are under the MIT License.

```sh
speech voice irodori-tts-mf me.wav me.voice.gguf
speech tts irodori-tts-mf --add-voice me=me.voice.gguf --voice me -o out.wav "明日の東京は晴れです。"
speech tts irodori-tts --add-voice me=me.voice.gguf --voice me --steps 16 --speed 1.2 -o out.wav "明日の東京は晴れです。"
speech tts irodori-tts-mf --voice none --instructions "低く落ち着いた男性の声で、ゆっくりと読み上げてください。" -o out.wav "明日の東京は晴れです。"
```

## What it does

- `irodori-tts-mf` samples in 4 steps and is the fastest. `irodori-tts` samples in 40 steps by default with guidance,
  which makes it slower and lets a request tune more. `irodori-tts-large` samples as `irodori-tts` does with a model four
  times as large: it follows a voice described in words and a reference more closely, reads kanji slightly less
  accurately, and is two to four times slower.
- It makes a whole sentence's speech at 48 kHz, its length predicted beforehand, and ends it where the model goes
  silent rather than at the predicted length.
- Audio comes after the whole sentence is made, in windows: the first 0.48 s, then windows sized to stay ahead of
  playback. The windows do not change the audio, so a seed repeats its samples.
- The text is normalized as the official runtime does it. The 56 emoji the model reads as directions are kept: 🤭 a
  giggle, 😮‍💨 a sigh, 👂 a whisper and the rest of the runtime's `ALLOWED_ANNOTATION_EMOJIS`.
- A voice can be described in words (`instructions`), such as
  「落ち着いた女性の声で、近い距離感でやわらかく自然に読み上げてください。」. With a reference, the speech keeps the
  reference's voice and follows the description where it can; with the voice `none`, the description alone chooses the
  voice.

Not supported: LoRA adapters and the watermark. A seed gives other audio than the same seed in the official runtime.

## Voices

A voice is one of these:

- **`none`**: the model chooses the voice.
- **A reference WAVE file** of at most 120 s, at any rate. Adding it encodes it each time, which takes 0.4 to 0.7 s for
  10 s of audio.
- **A voice file**, which `speech voice` writes once from one or more references. It loads in under 0.03 s and works
  with every model in any type; a model of another codec refuses it.
- **A voice file of a speaker-inversion embedding**, which `speech voice` makes from the `.speaker.safetensors` file the
  official training saves. It works only with the model it was made for.

A voice file may join several references, up to 120 s together. Each is brought to the model's loudness, -16 LUFS, or to
another (`--lufs`), or kept as recorded (`--keep-loudness`). `--add-voice` and the worker's `add_voice` take one file at
the model's loudness, so a voice of several references or another loudness is made into a voice file first.

```sh
speech voice irodori-tts-mf take-1.wav take-2.wav take-3.wav --lufs -23 three-takes.voice.gguf
speech voice Irodori-TTS-859M-v4.1-F16.gguf my-speaker.speaker.safetensors my-speaker.voice.gguf
```

## Long text

- A request speaks at most 30 s. A text whose speech the model predicts to last longer is refused with `out_of_range`
  (`text`), with the predicted length in the message, and so is a text of more than 256 tokens. A `speed` above 1 that
  brings the length within 30 s is followed.
- A few sentences can pass 30 s, so a request should be one sentence. `speech tts` and `speech serve` speak a longer
  text a sentence at a time, and cut a sentence at its commas only when it is too long for one request. The worker cuts
  a text that is refused after its sentences, its commas or its spaces.
- `irodori-tts-mf` can slur or garble a few words in the middle of a long sentence and then speak normally again. It
  begins at about 18 s of speech, about 100 characters, and is more frequent past 20 s; the official runtime does the
  same. Cut a long sentence at its commas yourself to avoid it.
- Give a reference or a voice file for a text of several parts, so that every part keeps one voice. With the voice
  `none`, the model may choose another voice for each part.

## Options

| Option | Default | Notes |
|---|---|---|
| `voice` | required | `none`, or a voice added since loading |
| `language` | `auto` | `ja`; checked, not used |
| `seed` | drawn | 0 to 2^53 - 1 |
| `steps` | 4 (`irodori-tts-mf`), 40 (the others) | 1 or more |
| `seconds` | none | 0.5 to 30: fixes the length instead of predicting it |
| `duration_scale` | 1 | above 0: multiplies the predicted length |
| `speed` | 1 | 0.25 to 4: divides the length |
| `instructions` | `""` | the voice and the way of speaking in words, at most 512 tokens |
| `keep_tail` | false | keep the whole length, rather than end where the speech goes silent |
| `tail_window_size`, `tail_std_threshold`, `tail_mean_threshold` | 20, 0.05, 0.1 | how silence is found: this many frames with a spread and a mean under these |
| `cfg_scale_text`, `cfg_scale_speaker`, `cfg_scale_instructions` | 3, 5, 3 | the guidance's scales; 0 turns that condition's guidance off |
| `cfg_guidance_mode` | `independent` | `joint` guides every condition in one branch at one scale; `alternating` guides one condition a step, in turn |
| `cfg_min_t`, `cfg_max_t` | 0.5, 1 | the guidance runs while the step's time lies between them |
| `speaker_uncond_mode` | `mask` | `noise` replaces the speaker with noise in the unguided branch |
| `sway_coeff` | 0 | Sway Sampling: below 0 the steps gather near the noise, above 0 near the speech; the runtime's own `sway` uses -1 |
| `truncation_factor` | none | multiplies the starting noise |
| `rescale_k`, `rescale_sigma` | none | temporal score rescaling; both or neither |
| `speaker_kv_scale` | 1 | above 1, the speech follows the voice more closely |
| `speaker_kv_min_t`, `speaker_kv_max_layers` | 0.9, 12 (24 for `irodori-tts-large`) | the steps and layers that `speaker_kv_scale` applies to |

`irodori-tts-mf` takes the options down to `tail_mean_threshold`; the options from `cfg_scale_text` on are the
runtime's sampling settings, which only `irodori-tts` and `irodori-tts-large` take. `speech info` shows each option's
range. A request whose options contradict each other, or set one that another leaves without effect, is refused before
any work, naming the option: `seconds` with `duration_scale`, for example, or the guidance's settings with both scales
at 0.

## Accuracy

Every stage is checked against the official implementation's tensors:

| Check | Result |
|---|---|
| Normalization and tokens of 164 texts | the official tokens on the CPU and on Metal; on Vulkan, on the 51 texts without emoji |
| Decoded audio | 119 dB SNR on the CPU in F32, 68 dB on Metal in F32 and on Vulkan with the F16 model and the F32 codec |
| Whole synthesis from the official noise | the official length on every device; 75 to 110 dB on the CPU in F32, 22 to 61 dB on Metal in F32, 58 dB on Vulkan (`irodori-tts-mf`, F16) |
| `irodori-tts-large`: tokens of 164 texts and 18 captions | the official tokens on every device |
| `irodori-tts-large`: whole synthesis of a short sentence | 76.7 dB on the CPU in F32, 15 to 16 dB on Metal, 58.7 dB on Vulkan with F16 |

On a GPU the audio is the same speech rather than the same waveform, since the GPU's matrix kernels round differently.

The CER of speech-bench's 20 Japanese sentences (`prompts/speak-ja-JP.json`) in a voice file of one reference, in each
model's default type, with seeds 1 and 2 (seed 1 for `irodori-tts-large`), as `qwen3-asr-1.7b` hears them:

| Model | CER, M5 / RTX 2080 |
|---|---|
| `irodori-tts-mf` | 6.1% / 6.4% |
| `irodori-tts`, 16 steps | 3.2% / 3.2% |
| `irodori-tts-large`, 16 steps | 5.6% / 5.8% |
| `irodori-tts-large`, 40 steps | 5.0% / 5.0% |

## Weight types

Each model comes in five types, and `NAME:TYPE` fetches one (`speech tts irodori-tts:q8_0`). The codec stays F32 in
every type, so the files shrink less than other models'. `irodori-tts-large` fetches Q8_0, which sounds as F16 does in
half the memory and leaves room on a GPU of 8 GB.

speech-bench's 20 Japanese sentences in a voice file of one reference with seed 1, `irodori-tts` and
`irodori-tts-large` at 16 steps, on an Apple M5 with Metal and an RTX 2080 with Vulkan: the CER is of the speech as
`qwen3-asr-1.7b` hears it, the memory the process's peak on the M5, whose GPU shares it, the VRAM the video memory in use
on the RTX 2080, and the RTFx the seconds of audio over the seconds they took, so larger is faster.

| Model | Type | File | CER, M5 / RTX 2080 | Memory, M5 | VRAM, RTX 2080 | RTFx, M5 / RTX 2080 |
|---|---|---|---|---|---|---|
| `irodori-tts-mf` | F16 | 1.92 GB | 6.0% / 6.3% | 2.04 GB | 2.30 GB | 9.6 / 18 |
| `irodori-tts-mf` | Q8_0 | 1.21 GB | 9.0% / 8.6% | 1.33 GB | 1.59 GB | 9.7 / 18 |
| `irodori-tts-mf` | Q6_K | 1.04 GB | 8.1% / 8.1% | 1.17 GB | 1.44 GB | 9.5 / 18 |
| `irodori-tts-mf` | Q5_K | 0.95 GB | 5.0% / 5.0% | 1.07 GB | 1.33 GB | 9.7 / 18 |
| `irodori-tts-mf` | Q4_K | 0.86 GB | 7.8% / 8.8% | 0.99 GB | 1.25 GB | 9.8 / 18 |
| `irodori-tts` | F16 | 1.91 GB | 3.1% / 3.2% | 2.04 GB | 2.39 GB | 5.2 / 8.4 |
| `irodori-tts` | Q8_0 | 1.20 GB | 3.5% / 3.2% | 1.34 GB | 1.69 GB | 5.2 / 8.5 |
| `irodori-tts` | Q6_K | 1.03 GB | 3.3% / 3.3% | 1.17 GB | 1.54 GB | 5.0 / 8.3 |
| `irodori-tts` | Q5_K | 0.94 GB | 3.5% / 3.2% | 1.08 GB | 1.43 GB | 5.0 / 8.3 |
| `irodori-tts` | Q4_K | 0.86 GB | 4.2% / 3.2% | 1.00 GB | 1.35 GB | 5.1 / 8.5 |
| `irodori-tts-large` | F16 | 6.96 GB | 5.1% / - | 7.2 GB | 7.5 GB | 1.7 / 3.6 |
| `irodori-tts-large` | Q8_0 | 3.88 GB | 5.6% / - | 4.1 GB | 4.4 GB | 1.7 / 3.4 |
| `irodori-tts-large` | Q6_K | 3.27 GB | 5.3% / - | 3.5 GB | - | 1.7 / - |
| `irodori-tts-large` | Q5_K | 2.93 GB | 5.1% / - | 3.1 GB | - | 1.6 / - |
| `irodori-tts-large` | Q4_K | 2.62 GB | 5.3% / - | 2.8 GB | - | 1.7 / - |

The CER of one type moves by a point or two from seed to seed and between the two machines, and more for
`irodori-tts-mf`.

## Speed

speech-bench's 20 Japanese sentences in a voice file of one reference, one request at a time through the worker, in each
model's default type, with seeds 1 and 2 (seed 1 for `irodori-tts` at 40 steps and for `irodori-tts-large`). The time to
first audio includes the whole sentence's sampling, so it grows with the sentence.

| Model | Device | Time to first audio, p50 | Time to first audio, p90 | RTFx |
|---|---|---|---|---|
| `irodori-tts-mf` | Apple M5, Metal | 0.16 s | 0.28 s | 9.0 |
| `irodori-tts-mf` | RTX 2080, Vulkan | 0.12 s | 0.19 s | 18 |
| `irodori-tts`, 16 steps | Apple M5, Metal | 0.75 s | 1.74 s | 4.9 |
| `irodori-tts`, 16 steps | RTX 2080, Vulkan | 0.52 s | 1.14 s | 8.5 |
| `irodori-tts`, 40 steps | Apple M5, Metal | - | - | 2.9 |
| `irodori-tts-large`, 16 steps | Apple M5, Metal | 2.11 s | 7.92 s | 1.7 |
| `irodori-tts-large`, 16 steps | RTX 2080, Vulkan | 1.24 s | 3.80 s | 3.4 |
| `irodori-tts-large`, 40 steps | Apple M5, Metal | 5.34 s | 19.8 s | 0.76 |
| `irodori-tts-large`, 40 steps | RTX 2080, Vulkan | 3.14 s | 10.0 s | 1.4 |

The official runtime runs `irodori-tts-large` in FP32 in 36 GB on the M5, at an RTFx of 0.31, and on the RTX 2080 only
in BF16, at an RTFx of 0.03.
