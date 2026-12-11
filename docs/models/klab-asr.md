# KLab-ASR

This page describes speech.cpp's port of TUT-SLP-lab's KLab-ASR, an NVIDIA NeMo
[FastConformer](https://arxiv.org/abs/2305.05084) recognizer with a CTC head that writes the text of Japanese speech
without punctuation.

| Name | Upstream | Languages | File |
|---|---|---|---|
| `klab-asr-v1.0` | [TUT-SLP-lab/KLab-ASR-v1.0](https://huggingface.co/TUT-SLP-lab/KLab-ASR-v1.0) | ja, without punctuation | `KLab-ASR-613M-v1.0-Q8_0.gguf`, 0.65 GB |

```sh
speech asr klab-asr-v1.0 utterance.wav                        # the text on stdout
speech asr klab-asr-v1.0 --timestamps utterance.wav           # with the time of each token
speech asr klab-asr-v1.0 --vad silero-vad meeting.wav         # a long recording, by the regions where someone speaks
speech worker klab-asr-v1.0                                   # a recognition worker
speech serve klab-asr-v1.0                                    # POST /v1/audio/transcriptions
```

## What it does

- It writes the text NeMo's `transcribe()` writes, with greedy CTC decoding: kanji and kana, without punctuation.
- A request is recognized whole, however long. The model attends over the whole request, so its time and memory grow
  with the square of its length. The model's card asks for audio over about 30 s to be cut first: recognize a long
  recording by the regions where someone speaks, with `--vad silero-vad` or the server's `chunking_strategy`.
- On a GPU, the encoder and the CTC head run on the GPU, and the CPU takes each frame's most likely token.
- With `timestamps`, each token spans the frames it was heard on, 80 ms each, as in NeMo. The model writes no
  punctuation, so a request's text is one segment.
- The weights are under the Creative Commons Attribution-NonCommercial 4.0 license: they may be used for
  non-commercial purposes only ([models.md](../models.md#licenses)).

## Options

| Option | Default | Notes |
|---|---|---|
| `language` | `auto` | `ja` or `auto`. The model is not told it; it is only checked |
| `timestamps` | false | add the tokens and segments with their times in seconds |

## Accuracy

Every stage is checked against NeMo's tensors on four Japanese recordings of FLEURS' test split, of 6 to 65 s:

| Check | Result |
|---|---|
| on the CPU in F32 on an Apple M5 | NeMo's frame labels, tokens, text and times on all four |
| on the CPU in F16, and on Metal in F32 and F16 | NeMo's text on all four |
| on Vulkan in F16 on an RTX 2080, the recordings of 6 and 10 s | NeMo's text on both |
