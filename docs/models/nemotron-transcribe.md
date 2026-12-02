# Nemotron 3.5 Transcribe

This page describes speech.cpp's port of NVIDIA's
[Nemotron 3.5 Transcribe](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B), a speech model of 30B
parameters with 4B active, which writes speech word for word in 40 languages, as they are spoken, can be told the
names and terms the audio holds, and tells who speaks and when each word is said.

| Name | Upstream | File |
|---|---|---|
| `nemotron-3.5-transcribe` | [nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B) | `NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-IQ4_NL.gguf`, 19.0 GB |

```sh
speech asr nemotron-3.5-transcribe meeting.wav
speech asr nemotron-3.5-transcribe --prompt "Nemotron, FLEURS" meeting.wav
speech asr nemotron-3.5-transcribe --speakers meeting.wav         # FILE, START, END, SPEAKER, TEXT
speech asr nemotron-3.5-transcribe --timestamps --format json meeting.wav
speech asr nemotron-3.5-transcribe --vad silero-vad --diarize nemotron-3-diarization meeting.wav
speech serve nemotron-3.5-transcribe silero-vad                  # POST /v1/audio/transcriptions, with "prompt"
```

## What it does

- It writes what the model card's verbatim instruction asks: the words as spoken, fillers and repetitions included,
  with punctuation and capitals, in the language spoken, which may change within a recording. It does not translate.
- It takes up to an hour of audio at once, and writes the text the official implementation, NeMo's
  `SALMAutomodel.generate()`, writes with greedy decoding, after the model card's guardrail against loops: a character
  repeated more than 20 times, or a block repeated 20 times or more, is kept once. A text that falls into such a loop
  ends there, where the official implementation writes on until its limit, and its stop is `model_limit`.
- It writes no language: the result names none.
- With `speakers`, it asks with the card's prompt for speaker tags. The tags leave the text, and each segment carries
  its speaker, numbered from 0 in the order they first speak, and ends where the speaker changes or a sentence ends.
  `prompt` cannot be given with it.
- With `timestamps`, each token is a word, or a letter or number of Japanese or Chinese, timed to the millisecond by
  the checkpoint's CTC head and NeMo's alignment as the official implementation times it. A token holds the spaces
  before it and the marks after it, so the tokens joined are the text, in its order, where two speakers' words may
  overlap in time.

Where the alignment cannot time the text, the result keeps the text and has no tokens and no segments, and says why
(`speech_result_untimed()`, `"untimed"` in JSON): a character the CTC head cannot spell, such as 鬱 or full-width
digits, a speaker the model wrote whose voice the speaker branch does not hear, more words than the audio holds, and
Thai, whose words this release does not segment.

Not supported: the card's other tasks (translation, questions about the audio and instructions of one's own), and its
multi-token prediction, which speeds up decoding on a GPU server.

On near silence the model can write words no one said, as the official implementation does: on a quiet recording of
noise, it wrote `Um, I think I'm gonna go- go ahead and start with the first one.` Give it the regions where someone
speaks (`--vad silero-vad`) for recordings with long silences.

## Options

| Option | Default | Notes |
|---|---|---|
| `prompt` | `""` | names and terms the audio may hold, as the card's contextual transcription takes them: `Nemotron, FLEURS` |
| `speakers` | `false` | who speaks: segments with their speakers, the speaker tags out of the text |
| `timestamps` | `false` | each word's start and end in seconds, and segments |
| `language` | `auto` | one of the 40 languages, a region or script of one, or `auto`. It is checked and steers nothing: the model writes the language spoken |
| `experts_on_cpu` | `true` | `false` refuses a request to a model whose GPU leaves some of its experts to the CPU (below) |

The languages are `ar` `bg` `bn` `cs` `da` `de` `el` `en` `es` `et` `fi` `fr` `he` `hi` `hr` `hu` `id` `it` `ja` `ko`
`lt` `lv` `mr` `mt` `nl` `pl` `pt` `ro` `ru` `sk` `sl` `sv` `ta` `te` `th` `tl` `tr` `uk` `vi` `zh`.

## Devices and memory

The model needs its whole file in memory, and from its load on the keys and values of an hour of audio and the
buffers of its largest graphs, about 2.0 GB beyond the weights.

- **A GPU that holds the whole model computes it all**, as an Apple M5 with 32 GB does with the IQ4_NL file: 18.3 GiB
  of Metal's memory at the load, and 18.4 GiB through an hour of audio.
- **A GPU that does not hold it keeps the experts of as many layers as its free memory holds**, beside the rest of the
  model and what the largest request needs, and the CPU computes the experts of the other layers with the load's
  threads (`--threads`). In IQ4_NL the model then needs about 3.7 GB free on the GPU for its weights outside the experts
  (1.7 GB), the caches and the graphs, and each of its 23 layers of experts takes 0.72 GB more on the GPU or in the
  CPU's memory. The load says so:

  ```
  Nemotron 3.5 Transcribe computes the experts of 18 of its 23 layers of experts on the CPU, since Vulkan0 holds those of 5 beside the rest of the model; a GPU with more memory free runs it faster
  ```

- **`experts_on_cpu` false** refuses a request to such a model, for a caller that wants the GPU's speed or nothing.

## Accuracy

Every stage is checked against NeMo's official modules and Transformers' NemotronH, on seven requests made of FLEURS
clips (a Japanese and an English utterance, a meeting of 98 s with five voices, and quiet noise) with the card's
instructions, on an Apple M5:

| Check | F32 on the CPU | F32 on Metal |
|---|---|---|
| The audio's rows the language model takes | 79.2 dB SNR | 52.3 dB SNR |
| The language model's 52 layers, each from its own input | 115.4 dB over the prompt, 97.4 dB decoding | 67.8 dB and 74.0 dB |
| The recognition of the five requests of the verbatim and contextual instructions | the official tokens and text of every one | |

Where two of a layer's experts score within float32's rounding of each other, the port may choose the other, as the
official code may on another machine; the checks leave out such rows, 45 of 76,521 on the CPU and 1,550 on Metal.

The times are checked against NeMo's alignment on the same requests' transcripts, the meeting's with speaker tags and
five changed to fail or to move a speaker: every stage of the alignment gives NeMo's values exactly, and from the audio
through the port's own perception module and CTC head, every one of 2,573 words has NeMo's times on the CPU, and 10
differ on Metal.

## Weight types

The model comes in three types; `nemotron-3.5-transcribe` fetches IQ4_NL, and `NAME:TYPE` another
(`speech asr nemotron-3.5-transcribe:q8_0`). Its language model's rows are not whole blocks of a K-quant, so there are no
Q6_K, Q5_K and Q4_K files, and IQ4_NL, of 4.5 bits a weight, takes their place. speech-bench, with Vulkan: the CER on
[asr-ja-bench](https://huggingface.co/datasets/third-intelligence/asr-ja-bench) v1.1, the 18,318 utterances (23.4 hours)
of five public Japanese test sets (JSUT, JVNV, TEDxJP-10K, FLEURS and SpeechBSD), each heard whole and scored with jacer
1.2.0 as Haas-ja-v1.0's card scores it, each set's CER weighted by its hours, on 2026-12-02, F16 and Q8_0 on an RTX PRO
6000 and IQ4_NL on an H100, with the CER accepting other spellings of the same words after the slash; and on an H100 on
2026-10-29, the WER on the first 100 utterances of FLEURS' English test set, trimmed to the voice, the GPU's memory and
the RTFx on the first 100 of its Japanese test set.

| Type | File | CER on asr-ja-bench | FLEURS en WER | The GPU's memory | RTFx, FLEURS ja |
|---|---|---|---|---|---|
| F16 | 67.4 GB | 6.91% / 4.75% | 8.73% | 61.6 GiB | 17 |
| Q8_0 | 35.8 GB | 6.96% / 4.80% | 8.64% | 33.4 GiB | 23 |
| IQ4_NL | 19.0 GB | 7.17% / 5.00% | 8.77% | 18.4 GiB | 24 |

On an Apple M5 with Metal, the IQ4_NL file gives 8.68% on FLEURS en.

## Speed

speech-bench on 2026-10-29, one utterance at a time through the worker, IQ4_NL: the first 100 utterances of FLEURS's
Japanese and English test sets and of Common Voice 8.0's Japanese test set, trimmed to the voice. The RTFx is the
seconds of audio over the seconds they took, so larger is faster; the memory is the process's on the M5, whose GPU
shares it, and the GPU's on the H100. A recognition writes a token at a time, so a short utterance with many words takes
longest for its length.

| Device | p50 latency, FLEURS ja / CV ja / FLEURS en | RTFx, FLEURS ja / CV ja / FLEURS en | Memory | Load |
|---|---|---|---|---|
| Apple M5 (32 GB), Metal | 1.29 s / 0.61 s / 0.88 s | 7.0 / 5.4 / 8.5 | 17.2 GiB | 5 to 6 s |
| H100 (80 GB), Vulkan | 0.39 s / 0.22 s / 0.29 s | 24 / 13 / 26 | 18.4 GiB | 7 s |

On an RTX 2080 (8 GB) with Vulkan and an i9-9900K, which leaves the experts of 18 of the 23 layers to the CPU,
`speech asr` wrote 9 s of English in 3.2 s and a 98 s meeting in 46 s, RTFx 2.8 and 2.1, with 6.1 GiB of the GPU's
memory and 13 GB of the CPU's for the experts, after a load of 40 to 48 s.

The first request after a GPU's driver first meets the model, after an install or a driver update, also waits for its
shaders to compile: 5 to 11 s on the H100.
