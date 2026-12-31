# chibi-asr-v2

This page describes speech.cpp's port of Simulacra's chibi-asr-v2, a recognizer of Japanese speech with 25M parameters
that writes the text while someone speaks, 320 ms at a time, or of a whole utterance at once. Its encoder is a
[Zipformer](https://arxiv.org/abs/2310.11230), and its transducer decodes by beam search or greedily.

| Name | Upstream | Languages | File |
|---|---|---|---|
| `chibi-asr-v2` | [simulacra-inc/chibi-asr-v2](https://huggingface.co/simulacra-inc/chibi-asr-v2) | ja, with punctuation | `chibi-asr-25M-v2-Q8_0.gguf`, 28.8 MB |

```sh
speech asr chibi-asr-v2 utterance.wav                                 # the text on stdout
speech asr chibi-asr-v2 --chunk-size-ms 320 talk.wav                  # the text a live stream ends with
speech asr chibi-asr-v2 --transcript-mode clean talk.wav              # without fillers
speech asr chibi-asr-v2 --keywords $'逆瀬川\nシミュラクラ' talk.wav       # with two words to prefer
speech asr chibi-asr-v2 --live --vad silero-vad                       # transcribe the microphone
speech worker chibi-asr-v2                                            # a recognition worker
speech serve chibi-asr-v2                                             # POST /v1/audio/transcriptions
```

## What it does

- A request is recognized whole, with the context of the whole utterance, unless it sets `chunk_size_ms`
  ([Streaming](#streaming)). It writes the text of the official package's `recognize()`, and a stream that of its
  `Stream`.
- The default is a beam search that keeps 8 hypotheses. `beam_size` 4 takes less time, and `decoding` `greedy` the
  least.
- Give it audio with speech, such as the stretches `--vad` finds. On audio without any, the beam search often writes a
  short word such as あっ。 or ああ。, as the official package's does: on 27 of 40 stretches of digital silence and 53 of 80
  of faint noise, 0.5 to 20 s long, recognized whole. A stream wrote one on none of the silence and on 20 of the noise,
  or 16 with `decoding` `greedy`, which wrote none on whole audio. With `--vad silero-vad`, none of the 120 got a text.
- On a GPU, the encoder runs on the GPU and the decoding on the CPU, whose small steps it computes in less time. The
  first request that decodes on the CPU copies the weights the decoding reads into the CPU's memory and keeps them. The
  CPU then computes with `--threads`.

Not supported: the text so far that the package's `Stream` gives after each chunk, whose end a later chunk may still
change. A stream here gives only text that no later audio changes.

## Fillers

The model writes six fillers as tokens of their own: えー、, あの、, あのー、, えっと、, えーと、 and ええと、. `transcript_mode`
`clean` leaves those tokens out, and the rest of the text stays as `verbatim`, the default, writes it.

The model sometimes spells a filler in ordinary characters instead. `clean` leaves such a filler out at the start of the
text, right after 、, 。, ？ or ！, and right after another filler it leaves out. A filler spelled anywhere else stays, such
as えっと、 after a word without a mark in 資料はえっと、, and so does a word without its 、, such as あの before a noun or ええ
for yes.

## Words to prefer

`keywords` lists words the search should prefer, such as names, one a line, each as the text should write it:

```sh
speech asr chibi-asr-v2 --keywords $'逆瀬川\nシミュラクラ' talk.wav
```

- Each character of a word raises the score of a hypothesis that writes it, and a hypothesis that leaves the word
  unfinished loses what it gained. `keywords_alpha` is that score.
- A word takes no readings, unlike [Haas](haas.md#a-custom-vocabulary)'s keywords, and a word with a character the model
  cannot write is refused.
- Greedy decoding has no score of its own for words, so with `decoding` `greedy` a request with `keywords` sets
  `keywords_alpha` too.
- The words apply to whole audio and to a stream alike, and `timestamps` works with them.

## Streaming

A request that sets `chunk_size_ms` to 320, the one size it takes, hears its audio in chunks of 320 ms and gives the text
a live stream of the same audio ends with.

- A stream is less accurate than recognizing the whole audio, since it writes each word without hearing what follows.
- With `decoding` `greedy`, each token is final once written. On eight clips of synthesized speech, the text came 0.3 s
  after its audio on average.
- With a beam search, a stream gives the text that all of its hypotheses share, which comes later: on average 2.6 s after
  its audio on the same clips with a beam of 4 and 5.3 s with a beam of 8, and 12.6 s at the most. Once the audio ends,
  the rest of the text comes at once.
- With `transcript_mode` `clean`, an end of the text that may be the start of a spelled filler, such as あの after a 、,
  waits until the next character tells. That delayed no character of the same clips. On 16 clips of phrases that begin
  like a filler, it delayed 16 of about 340 characters by 0.32 s greedily, 14 by 0.9 s on average with a beam of 4, and
  6 by 1.0 s with a beam of 8, by 1.6 s at the most. A reply of ええ alone comes when the audio ends.
- A program can give the audio a piece at a time through the C API ([c-api.md](../c-api.md#transcriptions)). Once the
  audio ends, the text is the one a request of the whole audio with `chunk_size_ms` gives.
- Live transcription (`speech asr --live`, `speech asr -` and `/v1/realtime`) recognizes each utterance again as it
  grows and once more when it ends, so that its final text has the accuracy of whole audio. With `--chunk-size-ms 320` it
  streams each utterance instead, which computes each second of audio once; add `--decoding greedy` for text that keeps
  up with the speaker.

```sh
speech asr chibi-asr-v2 --live --vad silero-vad --chunk-size-ms 320 --decoding greedy   # words as they are spoken
```

## Long audio

Audio of up to 60 s is recognized whole. Longer audio is cut into chunks of at most 60 s, each ending at the quietest
0.1 s of its last 5 s, and the texts of the chunks are joined. A word said across a cut can be written twice or not at
all. A stream cuts nothing, whatever the length.

## Options

| Option | Default | Notes |
|---|---|---|
| `language` | `auto` | `ja` or `auto`. The model is not told it; it is only checked |
| `timestamps` | false | add the tokens and segments with their times in seconds. A token spans the 40 ms it was written on, within the audio; a segment ends at a full stop, a question mark or an exclamation mark |
| `decoding` | `beam` | `beam` or `greedy` |
| `beam_size` | 8 | the hypotheses the beam search keeps, 4 or 8; refused with `decoding` `greedy` |
| `decode_on_cpu` | true | for a model on a GPU, decode on the CPU (true) or on the GPU (false). A model on the CPU decodes there either way |
| `keywords` | `""` | the words to prefer, one a line ([Words to prefer](#words-to-prefer)) |
| `keywords_alpha` | 1.5 with a beam of 8, 1 with a beam of 4 | what each character of a word adds to a hypothesis's score. Larger writes the words more often, also where they were not said |
| `chunk_size_ms` | none | 320: stream the audio in chunks of 320 ms rather than recognize it whole ([Streaming](#streaming)) |
| `transcript_mode` | `verbatim` | `verbatim`, or `clean` without the fillers ([Fillers](#fillers)) |

## Accuracy

Every stage is checked against the official package on eight clips of synthesized speech of 1 to 44 s, each whole and
streamed:

| Check | Result |
|---|---|
| greedy decoding and beams of 4 and 8, with and without words, on the CPU in F32 on an Apple M5 | the package's tokens and text in all 96 recognitions |
| the same on Metal, and on an RTX 2080 with Vulkan | the package's in 94; in the other 2, a text of 45 characters lacks one 、, which the package scores 0.00001 a character lower than its own |
| the same in F16, on the CPU and on Metal | the package's tokens and text in all 96 |
| the text without fillers, whole and streamed | the package's |
| audio streamed through the C API in pieces of several sizes | the text of the whole audio streamed at once |

## Weight types

The model comes in five types; `NAME:TYPE` fetches one (`speech asr chibi-asr-v2:f16`). In the Q6_K, Q5_K and Q4_K files,
over a quarter of the weights stay Q8_0, in matrices whose rows a K-quant cannot hold. Q6_K and Q5_K also keep the
decoding's matrices in Q8_0, a tenth of the weights, which makes their texts closer to F32's.

The table compares each type's texts with the F32 weights' on 72 clips of synthesized speech, each recognized whole and
streamed, greedily and with a beam of 8, on Metal: the share of the 288 texts that are the same, and the characters that
differ. The memory is the process's peak on the M5, whose GPU shares it, and the VRAM the video memory in use on the RTX
2080, both on audio of 44 s and 4 minutes, and the RTFx the seconds of audio over the seconds they took, whole and with
the default beam search, so that larger is faster:

| Model | Type | File | Same texts as F32 | Characters that differ | Memory, M5 | VRAM, RTX 2080 | RTFx, M5 / RTX 2080 |
|---|---|---|---|---|---|---|---|
| `chibi-asr-v2` | F16 | 51.4 MB | 288 of 288 | 0% | 326 MiB | 602 MiB | 235 / 93 |
| `chibi-asr-v2` | Q8_0 | 28.8 MB | 280 of 288 | 0.09% | 300 MiB | 582 MiB | 250 / 102 |
| `chibi-asr-v2` | Q6_K | 25.3 MB | 273 of 288 | 0.24% | 297 MiB | 585 MiB | 222 / 99 |
| `chibi-asr-v2` | Q5_K | 23.3 MB | 273 of 288 | 0.25% | 295 MiB | 583 MiB | 239 / 111 |
| `chibi-asr-v2` | Q4_K | 20.2 MB | 226 of 288 | 0.94% | 293 MiB | 574 MiB | 255 / 108 |

## Speed

The RTFx on four clips of synthesized speech of 4 to 44 s, one at a time, with the Q8_0 file:

| Model | Device | RTFx, whole | RTFx, streamed |
|---|---|---|---|
| `chibi-asr-v2`, beam search | Apple M5 | 250 | 61 |
| `chibi-asr-v2`, greedy | Apple M5 | 342 | 69 |
| `chibi-asr-v2`, beam search | RTX 2080 | 102 | 36 |
| `chibi-asr-v2`, greedy | RTX 2080 | 208 | 45 |
| `chibi-asr-v2`, beam search | Apple M5, on the CPU | 75 | 78 |
| `chibi-asr-v2`, greedy | Apple M5, on the CPU | 84 | 92 |
