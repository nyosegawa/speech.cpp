# Kanaria

This page describes speech.cpp's port of Parakeet Inc.'s Kanaria, a small recognizer of Japanese speech whose encoder
is derived from [Zipformer](https://arxiv.org/abs/2310.11230) with a ModernBERT branch, and whose transducer decodes
greedily or by beam search.

| Name | Upstream | Languages | File |
|---|---|---|---|
| `kanaria-v1.0` | [Parakeet-Inc/kanaria](https://huggingface.co/Parakeet-Inc/kanaria) | ja, with punctuation | `Kanaria-262M-v1.0-Q8_0.gguf`, 0.28 GB |

```sh
speech asr kanaria-v1.0 utterance.wav                         # the text on stdout
speech asr kanaria-v1.0 --decoding beam utterance.wav         # by beam search
speech asr kanaria-v1.0 --timestamps meeting.wav              # with times, a long recording in chunks
speech worker kanaria-v1.0                                    # a recognition worker
speech serve kanaria-v1.0                                     # POST /v1/audio/transcriptions
```

## What it does

- It writes the text of the model card's Python example, which decodes greedily, one token at most on each frame of
  40 ms. With `decoding` set to `beam`, it writes the text of the beam search of width 4 that Parakeet's app Parapper
  runs in its Accurate mode, which takes longer.
- A request needs at least 0.09 s of audio.
- On a GPU, the encoder runs on the GPU and the decoding where `decode_on_cpu` says. The first request that decodes on
  the CPU copies the weights the decoding reads into the CPU's memory and keeps them. The CPU then computes with
  `--threads`.

Not supported: Parapper's hotwords, and the card's INT8 encoder, in place of which speech.cpp has its own weight types.

## Long audio

Audio of up to 30 s is recognized whole. Longer audio is cut into chunks of at most 30 s, each ending at the quietest
0.1 s of its last 5 s, and the texts of the chunks are joined. A word said across a cut can be written twice or not at
all. `--vad silero-vad` or the server's `chunking_strategy` recognizes a recording by the regions where someone speaks
instead.

## Options

| Option | Default | Notes |
|---|---|---|
| `language` | `auto` | `ja` or `auto`. The model is not told it; it is only checked |
| `timestamps` | false | add the tokens and segments with their times in seconds. A token spans the frame it was emitted on; a segment ends at a full stop, a question mark or an exclamation mark |
| `decoding` | `greedy` | `greedy` or `beam` |
| `decode_on_cpu` | true for Q8_0 and K-quant files, false for F16 and F32 | for a model on a GPU, decode on the CPU (true) or on the GPU (false). A model on the CPU decodes there either way |

## Accuracy

Every stage is checked against the model card's example run by ONNX Runtime on the FP32 ONNX models, and the beam
search against Parapper's own over the same decoder and joiner, on four Japanese recordings of FLEURS' test split, of 6
to 45 s:

| Check | Result |
|---|---|
| greedy decoding, on the CPU and on Metal in F32 and F16 on an Apple M5 | the example's tokens, frames and text on all four |
| `decoding` `beam`, the same | Parapper's tokens, frames, text and score on all four |
