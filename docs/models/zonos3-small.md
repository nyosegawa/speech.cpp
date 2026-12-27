# ZONOS3-Small

[Zyphra's ZONOS3-Small](https://huggingface.co/Zyphra/ZONOS3-Small) recognizes speech and speaks text in a voice described in words or taken from a recording.

This port is experimental. Give the path of a locally converted file and select the CPU. The two files share the
same 61B mixture-of-experts architecture. Each contains everything for one task, including its audio networks.
Neither file is in the download catalog.

| Name | Upstream | Languages | File |
|---|---|---|---|
| Recognition | [Zyphra](https://huggingface.co/Zyphra/ZONOS3-Small) | 128 | `ZONOS3-Small-ASR-Q4_0.gguf`, 37 GB |
| Synthesis | [Zyphra](https://huggingface.co/Zyphra/ZONOS3-Small) | 128 | `ZONOS3-Small-TTS-Q4_0.gguf`, 41 GB |

```sh
speech asr ./ZONOS3-Small-ASR-Q4_0.gguf --device cpu talk.wav
speech asr ./ZONOS3-Small-ASR-Q4_0.gguf --device cpu --instructions "Describe the delivery in square brackets." talk.wav
speech tts ./ZONOS3-Small-TTS-Q4_0.gguf --device cpu --voice none --instructions "A soft, low voice." -o hello.wav "Hello."
speech tts ./ZONOS3-Small-TTS-Q4_0.gguf --device cpu --add-voice reader=reader.wav --voice reader -o answer.wav "Yes."
```

## What it does

- The library maps the file into memory. When the weights do not fit in RAM, the speed of reading the file from
  disk can dominate the time it takes to recognize or speak.
- Recognition takes up to 300 seconds in one window. It writes the most likely token at each step.
- Synthesis gives 44.1 kHz mono audio, up to 256 frames (about 17 seconds) per request. Split longer passages.
  The first audio comes after four frames, or at the end of a shorter utterance.
- Both tasks share a context of up to 16,384 rows per request, including references and generated output.

Not supported: timestamps, timed speaker segments, external text normalization, separate guidance scales,
incremental text input, translation, audio chat and tool calls.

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
