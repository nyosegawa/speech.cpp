# Cohere Transcribe

This page describes speech.cpp's port of Cohere Labs' [Cohere Transcribe 2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0),
a FastConformer encoder with a Transformer decoder, which writes speech in 14 languages, with punctuation and capitals,
word for word or without fillers.

| Name | Upstream | Languages | File |
|---|---|---|---|
| `cohere-transcribe-2.0` | [CohereLabs/cohere-transcribe-2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) | ar de el en es fr it ja ko nl pl pt vi zh | `cohere-transcribe-2.1B-v2.0-Q8_0.gguf`, 2.29 GB |
| `cohere-transcribe-2.0-nano` | [CohereLabs/cohere-transcribe-2.0-nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) | ar de el en es fr it ja ko nl pl pt vi zh | `cohere-transcribe-456M-v2.0-Q8_0.gguf`, 0.49 GB |

```sh
speech asr cohere-transcribe-2.0 --language ja meeting.wav                  # Japanese, forced
speech asr cohere-transcribe-2.0 meeting.wav                                # the language left to the model
speech asr cohere-transcribe-2.0 --transcript-mode clean meeting.wav        # without fillers and repetitions
speech asr cohere-transcribe-2.0-nano --vad silero-vad --format json lecture.wav
speech serve cohere-transcribe-2.0 silero-vad                              # POST /v1/audio/transcriptions
```

## What it does

- It writes the text transformers' implementation writes with greedy decoding, as the model card runs it.
- Its languages are `ar` `de` `el` `en` `es` `fr` `it` `ja` `ko` `nl` `pl` `pt` `vi` `zh`. Forced, the language is
  the result's language. Left to the model (`auto`), the model finds the language itself and the result names none.
  The model card finds a forced language more accurate on clips shorter than 4 s.
- It writes up to 506 tokens for each chunk of the audio ([Long audio](#long-audio)); a chunk that reaches them stops
  there, and the request says `model_limit`.

Not supported: the times of words, which the model's alignment heads give in the official implementation; and
streaming.

## Long audio

Audio over 30 s is cut as the official processor cuts it: into chunks of up to 35 s, each ending at the quietest
0.1 s of its last 5 s. Each chunk is recognized alone and the texts are joined, without spaces for Japanese and Chinese,
and, with the language left to the model, where most of the text's letters are Chinese characters or kana.

## Options

| Option | Default | Notes |
|---|---|---|
| `language` | `auto` | one of the 14 languages, which then steers the model, or `auto`, which lets it find the language |
| `transcript_mode` | `verbatim` | `verbatim` keeps fillers and repetitions; `clean` leaves them out |

## Accuracy

Every stage is checked against transformers' tensors on an Apple M5, on FLEURS clips from the model's repository: one
Japanese clip forced, one left to the model, an English clip in `clean`, and three recordings of 46 to 70 s joined from
them, which the model cuts into two or three chunks. The chunks of long audio are the official ones, sample for sample,
and the features with their dither the official features.

| Weights and device | `cohere-transcribe-2.0` | `cohere-transcribe-2.0-nano` |
|---|---|---|
| F32 on the CPU | the official ids and text on all 6 requests | the official ids and text on all 6 requests |
| F16 on the CPU, F32 or F16 on Metal | the official text on all 6 requests | the official text on all 6 requests |
| Q8_0 on Metal | the official text on all 6 requests | the official text on all 6 requests |
| Q8_0 on the CPU | the official text on 4 of 6 | the official text on all 6 requests |

A few frames of the encoder's output move far with any rounding of its activations, in transformers' own code as well;
where a Q8_0 text differs, a name is written another way (ロスB for ロスビー).
