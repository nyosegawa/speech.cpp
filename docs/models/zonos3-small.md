# ZONOS3-Small

[Zyphra's ZONOS3-Small](https://huggingface.co/Zyphra/ZONOS3-Small) recognizes speech and speaks text in a voice described in words or taken from a recording.

This experimental port runs on the CPU, Metal and Vulkan. The [two files](https://huggingface.co/sakasegawa/ZONOS3-Small-GGUF)
share the same 61B mixture-of-experts architecture. The first command for each task downloads the file for that
task, including its audio networks. Allow 78.16 GB if you use both.

| Name | Upstream | Languages | File |
|---|---|---|---|
| `zonos3-small-asr` | [Zyphra](https://huggingface.co/Zyphra/ZONOS3-Small) | 128 | `ZONOS3-Small-ASR-Q4_0.gguf`, 37.04 GB |
| `zonos3-small-tts` | [Zyphra](https://huggingface.co/Zyphra/ZONOS3-Small) | 128 | `ZONOS3-Small-TTS-Q4_0.gguf`, 41.11 GB |

```sh
speech asr zonos3-small-asr --device gpu talk.wav
speech asr zonos3-small-asr --device cpu --instructions "Describe the delivery in square brackets." talk.wav
speech tts zonos3-small-tts --device gpu --voice none --instructions "A soft, low voice." -o hello.wav "Hello."
speech tts zonos3-small-tts --device cpu --add-voice reader=reader.wav --voice reader -o answer.wav "Yes."
```

## What it does

- Recognition takes up to 300 seconds in one window. It writes the most likely token at each step.
- Synthesis gives 44.1 kHz mono audio, up to 256 frames (about 17 seconds) per request. Split longer passages.
  The first audio comes after four frames, or at the end of a shorter utterance.
- Both tasks share a context of up to 16,384 rows per request, including references and generated output.

Not supported: timestamps, timed speaker segments, external text normalization, separate guidance scales,
incremental text input, translation, audio chat and tool calls.

## Devices and memory

With `--device gpu`, the GPU holds the audio networks, the shared weights and the experts of as many of the
47 routed layers as fit alongside the cache and graph buffers. If the GPU cannot hold even the shared weights,
audio networks and working memory, loading fails. Use `--device cpu` to run the whole model on the CPU.

When some layers' experts stay on the CPU, the load reports how many. The CPU reads them from the memory-mapped
model file and uses the threads set by `--threads`. Disk reads can dominate the running time when the weights
do not fit in RAM, especially on a Mac where the GPU shares memory with the CPU. To require every expert on
the GPU, add `--experts-on-cpu=false` to either GPU command above.

## Voices

A WAVE recording can be 1 to 240 seconds long. A voice file can hold up to 16 separate speakers, with up to 240
seconds in all. Give the recordings to `speech voice` in speaker order. The first is `[speaker:1]` in the text,
the second is `[speaker:2]` and so on. You can include the words spoken in each recording with `--transcript`.
Use a recording you have permission to use.

## Streaming

With `--chunk-size-ms`, the recognizer reads a file as a stream. A live transcription through the C API uses
2,000 ms when no chunk size is set. It waits for just over 100 ms of audio beyond each chunk so that the last
one is long enough. Each chunk can add text and cannot change earlier words. Streaming and whole-file recognition
can give different words.

## Options

| Option | Default | Notes |
|---|---|---|
| `language` | `auto` | Both tasks check a language against the model's list. The model chooses the language itself. |
| `experts_on_cpu` | true | Set to false to refuse a GPU request that would compute some experts on the CPU. |
| `instructions` | empty | Describe the voice or delivery for synthesis, or how to write the transcript for recognition. |
| `prompt` | empty | Earlier words for whole-file recognition. Omit it when streaming. |
| `chunk_size_ms` | whole file | Recognition in chunks of 500 to 10,000 ms. |
| `voice` | required | For synthesis, use `none` or the name of a recording or voice file added with `--add-voice`. |
| `seed` | random | The seed of the synthesis sampler. |
| `temperature` | 0.75 | Set to zero to take the most likely audio code. |
| `top_k` | 80 | How many audio codes to consider, up to 128. Zero uses all 128 candidates. |
| `top_p` | 0.69 | Keep the most probable codes until their combined probability exceeds this fraction. |
| `repetition_penalty` | 2.4 | Discourage codes repeated in the last 96 rows of the first six codebooks. |
| `max_seconds` | based on text length | Stop after this many seconds of speech, rounded down to a whole frame at 15 frames per second. |

## Accuracy

These checks compare individual stages against the pinned Python implementation in float32. They do not measure
the recognition accuracy or voice quality of the complete Q4_0 model.

| Check | Result |
|---|---|
| Tokenization, prompts, masks and streaming events | Exact agreement |
| Audio code sampling with the same random draws | 4,440 of 4,440 codes agree |
| ZAC decoder, 11 frames to waveform | 108.9 dB SNR on CPU, 61.2 dB on Metal |

On ten Japanese recordings from JSUT (BASIC5000_0001 to BASIC5000_0010, one speaker), the Q4_0 recognizer
made 7 character edits in 194 reference characters (3.61% CER). Each recording was transcribed in one pass on
the CPU. The score uses speech-bench character normalization and excludes punctuation. It allows no alternate
spellings. This small sample says little about other speakers or languages.

In a Japanese synthesis check with a reference voice, the model read a weather forecast as written, but continued
past the end of a short reply (“はい。”). Listen to generated speech before using it.

## Speed

On the CPU of an Apple M5 with 32 GiB of unified memory, four CPU threads and the weights on an external SSD, one request
at a time, the model was slower than real time on the first request. These measurements exclude model loading.

| Q4_0 request | Audio | Processing time | RTFx |
|---|---:|---:|---:|
| Recognition, JSUT BASIC5000_0001, first request | 3.19 s | 47.814 s | 0.067 |
| Recognition, immediate repeat of the same recording | 3.19 s | 1.905 s | 1.675 |
| Synthesis, Japanese weather forecast with a saved voice | 4.40 s | 100.478 s | 0.044 |

The first audio for the forecast arrived after 78.767 s. The forecast was “明日の東京は晴れで、最高気温は二十四度の予報です。”
Repeating the same request can reuse cached weights. Performance on new recordings depends on memory and disk speed.

On the same Mac with Metal and four CPU threads, the GPU held 11 of the 47 layers of experts for recognition.
The same JSUT recording took 36.098 s on the first request and 33.507 s on the immediate repeat. With limited
unified memory the CPU can be faster, particularly on repeated inputs.

On a 48 GB NVIDIA A40 with Vulkan, each model ran separately with `--experts-on-cpu=false`. Synthesis used
the same forecast, `--voice none`, seed 7 and the description “A clear, calm female voice.” Recognition used
that synthesized recording, including the pauses. Both transcripts matched the input text. These are timings
of one example, not an accuracy benchmark.

| Q4_0 request | Audio | Processing time | RTFx |
|---|---:|---:|---:|
| Synthesis, first request | 7.13 s | 13.695 s | 0.52 |
| Recognition, first request | 7.13 s | 1.763 s | 4.05 |
| Recognition, immediate repeat | 7.13 s | 0.750 s | 9.51 |

The first audio arrived after 7.336 s. Loading took another 20.04 s for synthesis and 21.48 s for recognition.
