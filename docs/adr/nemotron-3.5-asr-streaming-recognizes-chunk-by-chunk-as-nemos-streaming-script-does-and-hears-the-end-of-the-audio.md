# Nemotron 3.5 ASR Streaming recognizes chunk by chunk, as NeMo's streaming script does, and hears the end of the audio

## Context

NVIDIA's nemotron-3.5-asr-streaming-0.6b and DeNA's fine-tune of it, nemotron-3.5-asr-streaming-0.6b-ja-dialogue, are
cache-aware FastConformer models: each conformer layer attends to the 56 frames of 80 ms before a chunk and to the
chunk's own frames, and its depthwise convolution sees only frames before its own. Their model cards measure them
streamed by NeMo's `speech_to_text_cache_aware_streaming_infer.py`, which feeds the audio a chunk at a time and carries
each layer's attention and convolution caches into the next chunk, and name the chunk by `att_context_size`
`[56, r]`, a chunk being r + 1 frames: 80, 160, 320, 560 and 1,120 ms in NVIDIA's card, which runs `[56,13]` in its
command, and 80, 320, 560 and 1,120 ms in DeNA's, whose results and command use `[56,6]`. NeMo's `transcribe()` runs the
whole audio through the encoder at once with the checkpoint's default context, that of 320 ms chunks.

Measured with NeMo 3.0.0 on the CPU in float32 on 2026-10-08, with three FLEURS ja_jp utterances and one en_us, at each
of the five chunks with the language given and with `auto`:

- The streamed encoder output and the output of one call over the whole audio with the same context agree within 6e-6,
  but at 80 ms: there the second chunk repeats 9 feature frames of which one exists, and the zeros of the other 8 pass
  through the subsampling's convolutions as features, where the whole audio's subsampling pads with zeros after each
  convolution. One subsampled frame differs, and with it one word of one utterance with `auto`.
- The stream stops before a last piece of fewer feature frames than the subsampling factor, 8, so that it never hears
  the last 2 to 6 frames of 10 ms. That lost the encoder's last frame, and with it the last full stop and language tag,
  of two utterances at 80, 160 and 320 ms, six of the twenty settings.

## Decision

- **A recognition runs the stream.** speech.cpp computes a request's audio chunk by chunk with the caches, as the
  streaming script does, rather than in one pass over the whole audio, so that its text is the one the model cards
  measured, at 80 ms too, and so that audio given a piece at a time gives the same text as the whole of it.
- **The chunk is the request option `chunk_size_ms`**, one of the sizes the file holds, which are those of the model's
  card: 80, 160, 320, 560 and 1,120 for NVIDIA's model, 80, 320, 560 and 1,120 for DeNA's. Its default is the size of
  the card's command, 1,120 ms for NVIDIA's model and 560 ms for DeNA's, also in the file. A size the file does not hold
  is refused.
- **The end of the audio is heard.** speech.cpp appends silence, zero samples, to the audio up to a whole encoder frame,
  so that the features, with the frame of zeros NeMo's preprocessor writes one hop past the audio and its buffer hears,
  fill whole subsampling groups, the last frames reach the encoder and the last chunk is computed as the script
  computes a last chunk. The model writes the last full stop of an utterance on that frame of zeros, so speech.cpp keeps
  it as NeMo's stream does. The check compares this with NeMo streaming the same audio with the same silence appended.
- **The decoding is the script's**: greedy RNN-T by label looping, at most the file's 10 tokens on one frame, its state
  carried from chunk to chunk. The models take no `decoding`, as the parakeet models do not.

The alternatives were turned down:

- One pass over the whole audio with the attention masked to the chunks, as `transcribe()` runs it. It is one graph
  where the stream takes one a chunk, but it gives another text at 80 ms, and audio given a piece at a time could not
  give the text of the same audio given whole.
- `transcribe()`'s default context as the default chunk. Neither card measures or recommends it, and the cards'
  commands run 1,120 and 560 ms.
- The option as NeMo's `att_context_size` pair, or as the right context alone. The left context is 56 in every setting
  the cards give, and both cards name the settings by their chunks in milliseconds; the name follows OpenAI's options
  in milliseconds (`silence_duration_ms`).
- Dropping the last frames as NeMo's buffer does. It loses the last full stop and language tag where the audio ends
  within a subsampling group, which depends only on the audio's length.
- Appending more silence, such as the 200 ms DeNA's server waits for before it takes the last chunk as final. A caller
  that wants it appends it; speech.cpp adds only what the subsampling needs.

## Consequences

A recognition of a whole recording takes one graph per chunk, fewer than one a second of audio at 1,120 ms and twelve and a
half at 80 ms. A streaming entry point can give the same chunks to the same computation as the audio arrives.
