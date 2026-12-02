# FastConformer

This page describes speech.cpp's port of NVIDIA NeMo's [FastConformer](https://arxiv.org/abs/2305.05084) recognizers,
which write the text of a recording: ReazonSpeech, two parakeet models, Haas, Nemotron 3.5 ASR Streaming, and DeNA's
fine-tunes of three of them for voice dialogue.

| Name | Upstream | Languages | File |
|---|---|---|---|
| `reazonspeech-v2` | [reazon-research/reazonspeech-nemo-v2](https://huggingface.co/reazon-research/reazonspeech-nemo-v2) | ja, with punctuation | `reazonspeech-nemo-619M-v2-Q8_0.gguf`, 0.66 GB |
| `parakeet-tdt_ctc-0.6b-ja` | [nvidia/parakeet-tdt_ctc-0.6b-ja](https://huggingface.co/nvidia/parakeet-tdt_ctc-0.6b-ja) | ja | `parakeet-tdt_ctc-0.6B-ja-Q8_0.gguf`, 0.66 GB |
| `parakeet-tdt-0.6b-v3` | [nvidia/parakeet-tdt-0.6b-v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) | 25 European languages, with punctuation and capitals | `parakeet-tdt-0.6B-v3-F16.gguf`, 1.26 GB |
| `haas-ja-v1.0` | [third-intelligence/Haas-ja-v1.0](https://huggingface.co/third-intelligence/Haas-ja-v1.0) | ja, with punctuation | `Haas-616M-ja-v1.0-Q8_0.gguf`, 0.66 GB |
| `parakeet-tdt_ctc-0.6b-ja-dialogue` | [dena-ai/parakeet-tdt_ctc-0.6b-ja-dialogue](https://huggingface.co/dena-ai/parakeet-tdt_ctc-0.6b-ja-dialogue) | ja, with punctuation | `parakeet-tdt_ctc-0.6B-ja-dialogue-Q8_0.gguf`, 0.66 GB |
| `haas-ja-v1.0-dialogue` | [dena-ai/Haas-ja-v1.0-dialogue](https://huggingface.co/dena-ai/Haas-ja-v1.0-dialogue) | ja, with punctuation | `Haas-616M-ja-dialogue-v1.0-Q8_0.gguf`, 0.66 GB |
| `nemotron-3.5-asr-streaming-0.6b` | [nvidia/nemotron-3.5-asr-streaming-0.6b](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b) | 28 languages, with punctuation and capitals | `nemotron-3.5-asr-streaming-0.6B-Q8_0.gguf`, 0.68 GB |
| `nemotron-3.5-asr-streaming-0.6b-ja-dialogue` | [dena-ai/nemotron-3.5-asr-streaming-0.6b-ja-dialogue](https://huggingface.co/dena-ai/nemotron-3.5-asr-streaming-0.6b-ja-dialogue) | ja, with punctuation | `nemotron-3.5-asr-streaming-0.6B-ja-dialogue-Q8_0.gguf`, 0.68 GB |

```sh
speech asr parakeet-tdt_ctc-0.6b-ja utterance.wav                  # the text on stdout
speech asr haas-ja-v1.0 --timestamps utterance.wav                 # Japanese with punctuation, with times
speech asr haas-ja-v1.0 --keywords $'Haas=ハース\nAIモデル' talk.wav    # with a custom vocabulary of two keywords
speech asr haas-ja-v1.0-dialogue --vad silero-vad reply.wav        # a reply in a voice dialogue
speech asr parakeet-tdt-0.6b-v3 --timestamps utterance.wav         # with the times of its segments
speech asr nemotron-3.5-asr-streaming-0.6b --language en reply.wav  # English, in chunks of 1.12 s
speech asr nemotron-3.5-asr-streaming-0.6b-ja-dialogue --chunk-size-ms 320 reply.wav  # in chunks of 0.32 s
speech asr reazonspeech-v2 --vad silero-vad meeting.wav            # a recording of minutes, by its regions of speech
speech asr reazonspeech-v2 --decoding greedy meeting.wav           # faster, with greedy decoding
speech worker parakeet-tdt_ctc-0.6b-ja                             # a recognition worker
speech serve parakeet-tdt-0.6b-v3                                  # POST /v1/audio/transcriptions
```

## What it does

- Each model writes the text NeMo's `transcribe()` writes by default: `reazonspeech-v2` with a beam search, the parakeet
  and Haas models with greedy decoding. Haas writes a rare character that its vocabulary lacks from its UTF-8 bytes, as
  its tokenizer does.
- A request is recognized whole, however long. The time and memory of `reazonspeech-v2` grow with the length of the
  audio, since it attends to a fixed window around each frame. The parakeet and Haas models attend over the whole
  request, so their time and memory grow with the square of its length.
- A long stretch that holds several sentences loses whole sentences, as in NeMo itself: on minutes of Common Voice ja
  clips joined with pauses, `reazonspeech-v2` dropped 522 of 600 sentences and `parakeet-tdt_ctc-0.6b-ja` 266.
  Recognize a long recording by the regions where someone speaks, with `--vad silero-vad` or the server's
  `chunking_strategy`.
- `parakeet-tdt-0.6b-v3` finds the language of the audio itself. Its languages are those of its model card: `bg` `cs`
  `da` `de` `el` `en` `es` `et` `fi` `fr` `hr` `hu` `it` `lt` `lv` `mt` `nl` `pl` `pt` `ro` `ru` `sk` `sl` `sv` `uk`.
- The `-dialogue` models are DeNA's fine-tunes for the replies of a voice dialogue. They write backchannels, short
  replies and numbers more accurately, and the parakeet and Haas ones write nothing for audio that holds only noise.
  DeNA measured those two behind Silero VAD, which `--vad silero-vad` and the server's `server_vad` run.
- On a GPU, the encoder runs on the GPU and the decoding where `decode_on_cpu` says. The first request that decodes on
  the CPU copies the weights the decoding reads into the CPU's memory and keeps them: 12 MB for the Q8_0 files of
  `reazonspeech-v2` and `parakeet-tdt_ctc-0.6b-ja`, and 35 MB for the F16 file of `parakeet-tdt-0.6b-v3`. The CPU then
  computes with `--threads`. Its arithmetic differs from the GPU's, so a long recording can come out a word different
  where two words score almost the same.

Not supported: the CTC head of `parakeet-tdt_ctc-0.6b-ja`, which NeMo does not decode with by default, and
`transcribe_longform()` of Haas's Python package; recognize a long recording by its regions instead.

## A custom vocabulary (Haas)

Both Haas models take the custom vocabulary of Haas's Python package, Haas-ASR. You list names and terms the model
rarely heard in training in `keywords`, and it then recognizes them more often and writes them as given:

- The decoding boosts each keyword's readings and written form. The text then writes each keyword it holds in its
  written form, whether the model wrote it in hiragana or katakana, full-width or not, and in any case or spacing. The
  result is Haas-ASR's text for the same words.
- Boosting can also change text where no listed word was said. As in Haas-ASR, audio without speech is not boosted, and
  `keywords_guard` keeps a change only where it holds a whole keyword. List only the keywords you need: each adds a
  small chance that a word is written where it was not said.
- A recognition with keywords gives its text alone, without times.
- Over HTTP, OpenAI's `keywords` array carries one keyword with its readings in each string
  ([server.md](../server.md)).

Files of Haas from before speech.cpp 0.9.4 hold no vocabulary; fetch the file again (`speech pull haas-ja-v1.0`) to
use one.

## Nemotron 3.5 ASR Streaming

The Nemotron models compute the audio a chunk at a time, as NeMo's cache-aware streaming does, and write NeMo's
streamed text for the same chunk. Each frame of 80 ms sees the 4.48 s before its chunk and the frames of its chunk
after it. A request is recognized whole, however long, in a time that grows with its length and a memory that does not.

`language` tells the model its language:

- A tag with a region picks that locale where the model has one (`en-GB`).
- A language alone picks the first locale the model card lists: `en` is `en-US`, `es` is `es-US`, `fr` is `fr-FR`, and
  `pt` is `pt-BR`.
- With `auto`, `nemotron-3.5-asr-streaming-0.6b` finds the language itself, and the result says which it heard.

The languages of `nemotron-3.5-asr-streaming-0.6b` are those of the 32 locales its card says it transcribes: `ar` `bg`
`cs` `da` `de` `en` `es` `et` `fi` `fr` `hi` `hr` `hu` `it` `ja` `ko` `nb` `nl` `pl` `pt` `ro` `ru` `sk` `sv` `tr` `uk`
`vi` `zh`. `nemotron-3.5-asr-streaming-0.6b-ja-dialogue` recognizes Japanese alone and writes numbers in kanji
(二十四時間); convert them afterwards where you need digits.

## Options

| Option | Default | Notes |
|---|---|---|
| `language` | `auto` | one of the model's languages. The Nemotron models are told it ([above](#nemotron-35-asr-streaming)); the others only check it |
| `timestamps` | false | add the tokens and segments with their times in seconds. A segment ends at a full stop, a question mark or an exclamation mark. Refused with `keywords` |
| `decoding` | `beam` | `reazonspeech-v2` only: `beam` or `greedy`. Greedy is faster and can write another text, often with fewer commas and full stops |
| `decode_on_cpu` | true for Q8_0 and K-quant files, false for F16 and F32 | for a model on a GPU, decode on the CPU (true) or on the GPU (false). A model on the CPU decodes there either way |
| `keywords` | `""` | Haas only: the custom vocabulary, one keyword a line: its written form, then `=` and the readings Haas would write for it, usually in kana (`Haas=ハース,ハウス`). A keyword Haas already writes as listed needs no readings (`AIモデル`) |
| `keywords_alpha` | 2 | Haas only: how strongly the keywords are boosted. Larger fixes more missed words and writes more words where they were not said |
| `keywords_guard` | true | Haas only: also decode without the keywords, and keep a change the keywords made only where it holds a whole keyword |
| `chunk_size_ms` | 1120, or 560 for `nemotron-3.5-asr-streaming-0.6b-ja-dialogue` | Nemotron only: the audio computed at a time, 80, 160, 320, 560 or 1120 ms for `nemotron-3.5-asr-streaming-0.6b` and 80, 320, 560 or 1120 ms for the ja-dialogue model. A larger chunk sees further ahead, so it is more accurate, and computes fewer chunks for the same audio, so it is faster |

## Accuracy

Every stage is checked against NeMo's tensors on utterances of FLEURS' test split, on an Apple M5:

| Model | Inputs | Checked on | Result |
|---|---|---|---|
| `reazonspeech-v2` | 8 ja_jp utterances and 2 joined inputs of 65 s and 311 s | CPU F32, CPU F16, Metal | NeMo's text on all ten, with beam search and with greedy decoding |
| `parakeet-tdt_ctc-0.6b-ja` | 3 ja_jp utterances, 6 to 26 s | CPU F32, CPU F16, Metal | NeMo's text on all three |
| `parakeet-tdt-0.6b-v3` | 12 utterances of en_us, de_de, fr_fr and es_419, 6 to 23 s | CPU F32, CPU F16, Metal | NeMo's text on all twelve |
| `haas-ja-v1.0` | 5 ja_jp utterances, 6 to 26 s, two of them with characters it writes from their bytes | CPU F32, CPU F16, Metal | NeMo's text on all five |
| `parakeet-tdt_ctc-0.6b-ja-dialogue` | 3 ja_jp utterances, 6 to 26 s | CPU F32, Metal | NeMo's text on all three |
| `haas-ja-v1.0-dialogue` | 11 ja_jp utterances, 6 to 26 s | CPU F32, Metal | NeMo's text on all eleven |
| `nemotron-3.5-asr-streaming-0.6b` | 3 ja_jp utterances, 6 to 26 s, and 1 en_us, each told its language and `auto`, at every chunk | CPU F32, Metal | NeMo's streamed text on all forty |
| `nemotron-3.5-asr-streaming-0.6b-ja-dialogue` | 3 ja_jp utterances, 6 to 26 s, at every chunk | CPU F32, Metal | NeMo's streamed text on all twelve |

The times of tokens and segments are NeMo's exactly with F32 weights, and with F16 weights decoding on Metal. Decoding
on the CPU with F16 weights, a token can fall one frame (80 ms) from NeMo's where two frames score almost the same: one
token in 2 of 20 decodings of `reazonspeech-v2`. On FLEURS' Japanese test split, the CER of the Nemotron models in Q8_0
is within 0.05 points of NeMo's streaming script.

Japanese recognition is measured on [asr-ja-bench](https://huggingface.co/datasets/third-intelligence/asr-ja-bench)
v1.1: the 18,318 utterances (23.4 hours) of five public test sets (JSUT, JVNV, TEDxJP-10K, FLEURS and SpeechBSD), each
heard whole and scored with jacer 1.2.0 as Haas-ja-v1.0's card scores it, each set's CER weighted by its hours. Measured on the M5 as well, the parakeet and Haas models give the same CER within 0.01
points.

The CER on asr-ja-bench of the file each name fetches, with the CER that accepts other spellings of the same words in
parentheses, the Nemotron models told `ja` at their default chunk; and the WER of `parakeet-tdt-0.6b-v3` in F16 on 300
English utterances of FLEURS on the M5, which is 8.78% on the RTX 2080:

| Model | CER on asr-ja-bench | WER on FLEURS en |
|---|---|---|
| `reazonspeech-v2`, beam search | 12.76% (8.58%) | - |
| `reazonspeech-v2`, greedy | 13.24% (9.27%) | - |
| `parakeet-tdt_ctc-0.6b-ja` | 7.23% (3.93%) | - |
| `parakeet-tdt-0.6b-v3` | - | 8.76% |
| `haas-ja-v1.0` | 6.13% (3.85%) | - |
| `parakeet-tdt_ctc-0.6b-ja-dialogue` | 6.59% (3.86%) | - |
| `haas-ja-v1.0-dialogue` | 6.71% (4.54%) | - |
| `nemotron-3.5-asr-streaming-0.6b`, 1120 ms | 11.99% (9.83%) | - |
| `nemotron-3.5-asr-streaming-0.6b-ja-dialogue`, 560 ms | 11.95% (9.39%) | - |

DeNA's model cards measure what the dialogue fine-tunes were made for: backchannels, conversational sentences and noise.

## Weight types

Each model comes in five types; `NAME:TYPE` fetches one (`speech asr parakeet-tdt-0.6b-v3:q8_0`). In the Q6_K, Q5_K
and Q4_K files the prediction network and the joint stay Q8_0.

The error is the CER on asr-ja-bench as in [Accuracy](#accuracy), with the CER that accepts other spellings after the
slash, or for `parakeet-tdt-0.6b-v3` the WER on FLEURS en; `reazonspeech-v2` decodes with beam search and the Nemotron
models run at their default chunk; the memory is the process's peak on the M5, whose GPU shares it, the VRAM the video
memory in use on the RTX 2080, and the RTFx the seconds of audio over the seconds they took, so that larger is faster:

| Model | Type | File | Error | Memory, M5 | VRAM, RTX 2080 | RTFx, M5 / RTX 2080 |
|---|---|---|---|---|---|---|
| `reazonspeech-v2` | F16 | 1.24 GB | 12.81% / 8.62% | 1.33 GiB | 1.25 GiB | 50 / 30 |
| `reazonspeech-v2` | Q8_0 | 0.66 GB | 12.76% / 8.58% | 0.79 GiB | 0.70 GiB | 72 / 34 |
| `reazonspeech-v2` | Q6_K | 0.51 GB | 12.75% / 8.55% | 0.65 GiB | 0.57 GiB | 69 / 34 |
| `reazonspeech-v2` | Q5_K | 0.43 GB | 12.84% / 8.64% | 0.58 GiB | 0.51 GiB | 69 / 32 |
| `reazonspeech-v2` | Q4_K | 0.36 GB | 13.15% / 8.78% | 0.50 GiB | 0.42 GiB | 71 / 34 |
| `parakeet-tdt_ctc-0.6b-ja` | F16 | 1.24 GB | 7.23% / 3.93% | 1.28 GiB | 1.23 GiB | 113 / 80 |
| `parakeet-tdt_ctc-0.6b-ja` | Q8_0 | 0.66 GB | 7.23% / 3.93% | 0.74 GiB | 0.69 GiB | 143 / 74 |
| `parakeet-tdt_ctc-0.6b-ja` | Q6_K | 0.51 GB | 7.23% / 3.94% | 0.60 GiB | 0.56 GiB | 136 / 80 |
| `parakeet-tdt_ctc-0.6b-ja` | Q5_K | 0.43 GB | 7.20% / 3.92% | 0.53 GiB | 0.48 GiB | 130 / 79 |
| `parakeet-tdt_ctc-0.6b-ja` | Q4_K | 0.36 GB | 7.50% / 4.01% | 0.45 GiB | 0.41 GiB | 143 / 73 |
| `parakeet-tdt-0.6b-v3` | F16 | 1.26 GB | 8.76% | 1.31 GiB | 1.35 GiB | 151 / 97 |
| `parakeet-tdt-0.6b-v3` | Q8_0 | 0.67 GB | 9.04% | 0.77 GiB | 0.80 GiB | 195 / 95 |
| `parakeet-tdt-0.6b-v3` | Q6_K | 0.52 GB | 8.87% | 0.63 GiB | 0.67 GiB | 181 / 100 |
| `parakeet-tdt-0.6b-v3` | Q5_K | 0.44 GB | 9.12% | 0.56 GiB | 0.60 GiB | 177 / 94 |
| `parakeet-tdt-0.6b-v3` | Q4_K | 0.36 GB | 9.51% | 0.49 GiB | 0.52 GiB | 193 / 92 |
| `haas-ja-v1.0` | F16 | 1.23 GB | 6.12% / 3.85% | 1.29 GiB | 1.32 GiB | 169 / 98 |
| `haas-ja-v1.0` | Q8_0 | 0.66 GB | 6.13% / 3.85% | 0.74 GiB | 0.78 GiB | 205 / 98 |
| `haas-ja-v1.0` | Q6_K | 0.51 GB | 6.12% / 3.85% | 0.61 GiB | 0.65 GiB | 192 / 99 |
| `haas-ja-v1.0` | Q5_K | 0.43 GB | 6.12% / 3.86% | 0.53 GiB | 0.58 GiB | 190 / 96 |
| `haas-ja-v1.0` | Q4_K | 0.35 GB | 6.16% / 3.90% | 0.46 GiB | 0.50 GiB | 205 / 90 |
| `parakeet-tdt_ctc-0.6b-ja-dialogue` | F16 | 1.24 GB | 6.58% / 3.86% | 1.30 GiB | - | - |
| `parakeet-tdt_ctc-0.6b-ja-dialogue` | Q8_0 | 0.66 GB | 6.59% / 3.86% | 0.76 GiB | - | - |
| `parakeet-tdt_ctc-0.6b-ja-dialogue` | Q6_K | 0.51 GB | 6.61% / 3.88% | 0.62 GiB | - | - |
| `parakeet-tdt_ctc-0.6b-ja-dialogue` | Q5_K | 0.43 GB | 6.60% / 3.87% | 0.54 GiB | - | - |
| `parakeet-tdt_ctc-0.6b-ja-dialogue` | Q4_K | 0.36 GB | 6.63% / 3.93% | 0.47 GiB | - | - |
| `haas-ja-v1.0-dialogue` | F16 | 1.23 GB | 6.70% / 4.53% | 1.29 GiB | - | - |
| `haas-ja-v1.0-dialogue` | Q8_0 | 0.66 GB | 6.71% / 4.54% | 0.74 GiB | - | - |
| `haas-ja-v1.0-dialogue` | Q6_K | 0.51 GB | 6.71% / 4.53% | 0.61 GiB | - | - |
| `haas-ja-v1.0-dialogue` | Q5_K | 0.43 GB | 6.71% / 4.55% | 0.54 GiB | - | - |
| `haas-ja-v1.0-dialogue` | Q4_K | 0.35 GB | 6.69% / 4.50% | 0.47 GiB | - | - |
| `nemotron-3.5-asr-streaming-0.6b` | F16 | 1.28 GB | 11.99% / 9.83% | 1.35 GiB | - | - |
| `nemotron-3.5-asr-streaming-0.6b` | Q8_0 | 0.68 GB | 11.99% / 9.83% | 0.82 GiB | - | - |
| `nemotron-3.5-asr-streaming-0.6b` | Q6_K | 0.53 GB | 12.01% / 9.84% | 0.67 GiB | - | - |
| `nemotron-3.5-asr-streaming-0.6b` | Q5_K | 0.45 GB | 12.43% / 10.26% | 0.59 GiB | - | - |
| `nemotron-3.5-asr-streaming-0.6b` | Q4_K | 0.37 GB | 13.01% / 10.86% | 0.52 GiB | - | - |
| `nemotron-3.5-asr-streaming-0.6b-ja-dialogue` | F16 | 1.28 GB | 11.94% / 9.35% | 1.34 GiB | - | - |
| `nemotron-3.5-asr-streaming-0.6b-ja-dialogue` | Q8_0 | 0.68 GB | 11.95% / 9.39% | 0.80 GiB | - | - |
| `nemotron-3.5-asr-streaming-0.6b-ja-dialogue` | Q6_K | 0.53 GB | 11.96% / 9.38% | 0.67 GiB | - | - |
| `nemotron-3.5-asr-streaming-0.6b-ja-dialogue` | Q5_K | 0.45 GB | 12.20% / 9.64% | 0.59 GiB | - | - |
| `nemotron-3.5-asr-streaming-0.6b-ja-dialogue` | Q4_K | 0.37 GB | 12.71% / 10.31% | 0.52 GiB | - | - |

The dialogue models run at the speed of the models they were fine-tuned from.

## Speed

speech-bench, one request at a time, with the file each name fetches. Common Voice ja is the 4,483 utterances of Common
Voice 8.0's Japanese test set, FLEURS ja the 650 utterances of FLEURS' Japanese test split, and FLEURS en 300 English
utterances of FLEURS; the Nemotron models run at their default chunk:

| Model | Set | Device | p50 latency | p90 latency | RTFx |
|---|---|---|---|---|---|
| `reazonspeech-v2`, beam search | Common Voice ja | Apple M5 | 0.049 s | 0.082 s | 71 |
| `reazonspeech-v2`, beam search | Common Voice ja | RTX 2080 | 0.096 s | 0.183 s | 35 |
| `reazonspeech-v2`, greedy | Common Voice ja | Apple M5 | 0.032 s | 0.047 s | 113 |
| `reazonspeech-v2`, greedy | Common Voice ja | RTX 2080 | 0.048 s | 0.087 s | 69 |
| `parakeet-tdt_ctc-0.6b-ja` | Common Voice ja | Apple M5 | 0.025 s | 0.032 s | 149 |
| `parakeet-tdt_ctc-0.6b-ja` | Common Voice ja | RTX 2080 | 0.047 s | 0.071 s | 81 |
| `parakeet-tdt-0.6b-v3` | FLEURS en | Apple M5 | 0.050 s | 0.076 s | 152 |
| `parakeet-tdt-0.6b-v3` | FLEURS en | RTX 2080 | 0.083 s | 0.113 s | 99 |
| `haas-ja-v1.0` | FLEURS ja | Apple M5 | 0.042 s | 0.063 s | 205 |
| `haas-ja-v1.0` | FLEURS ja | RTX 2080 | 0.097 s | 0.130 s | 98 |
| `nemotron-3.5-asr-streaming-0.6b`, 1120 ms | FLEURS ja | Apple M5 | 0.150 s | 0.227 s | 60 |
| `nemotron-3.5-asr-streaming-0.6b-ja-dialogue`, 560 ms | FLEURS ja | Apple M5 | 0.220 s | 0.340 s | 40 |
