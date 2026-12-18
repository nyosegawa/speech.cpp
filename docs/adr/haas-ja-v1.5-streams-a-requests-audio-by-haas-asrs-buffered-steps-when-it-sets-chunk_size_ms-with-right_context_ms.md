# Haas-ja-v1.5 streams a request's audio by Haas-ASR's buffered steps when it sets chunk_size_ms, with right_context_ms

## Context

Haas-ja-v1.5 is one set of weights trained both to recognize whole audio and to stream. Haas-ASR streams it with
NeMo's buffered algorithm, not a cache-aware one: at each step a buffer of up to `left` frames of 80 ms, a chunk and
`right` frames after it runs through the preprocessor, its features normalized over the buffer, and through the offline
encoder with every frame's attention and depthwise convolutions restricted to its chunk's window; the greedy TDT decoding
continues from step to step on the chunk's frames, so a token is final once written. `transcribe_streaming()` gives the
text a live stream of a recording ends with, and `StreamSession` the same steps as audio is pushed. The checkpoint's
`unified` config gives the window, 70, 2 and 8 frames, and the sizes it was trained on, chunks of 1, 2, 7 and 13 frames
and right contexts of 0, 1, 3, 7 and 13; Haas-ASR offers chunks of 1 and 2 frames and any right context between the
least and the most trained. Its offline `transcribe()` writes another text for the same audio.

speech.cpp has `chunk_size_ms` for Nemotron 3.5 ASR Streaming, a cache-aware model that always streams. Its C API
recognizes a request's audio whole (`speech_transcribe()`); detection, diarization and enhancement have calls that take
audio a piece at a time, recognition has none, and live transcription recognizes each utterance again as it grows.

## Decision

- **A request that sets `chunk_size_ms` runs the buffered stream over its whole audio** and gives
  `transcribe_streaming()`'s text; a request without it is the offline recognition. For Haas-ja-v1.5 the option has no
  default, and takes 80 or 160 ms, the chunks Haas-ASR offers within those the model was trained on.
- **`right_context_ms`, a new option of the C API**, is the audio after each chunk that the stream waits for and every
  frame of the chunk sees: a multiple of the 80 ms frame within the right contexts the model was trained on, by default
  the checkpoint's 640 ms. It is refused without `chunk_size_ms`, when the request runs.
- **The file holds the window** as keys of the FastConformer layout: the chunks a stream takes, the trained right
  contexts, the left context and the default chunk and right context. A model not trained to stream holds no chunks
  and none of the rest, and refuses both options.
- **The stream's steps are Haas-ASR's to the sample**, the chunk of silence it adds after the audio included, and its
  decoding is one greedy TDT decoding over the frames the steps decode, one after the other, which continues its state
  and its frame across steps as NeMo's label-looping decoding does from chunk to chunk. Its tokens' frames are those
  frames, which give the times of `timestamps`. `transcript_mode` and `voice` apply as to whole audio.
- **`keywords` with `chunk_size_ms` is refused** as `unsupported`, naming `keywords`. Haas-ASR boosts a stream through
  `boosting.StreamGuard`, which holds the end of the text back while two decodings disagree or a keyword may be
  starting; speech.cpp does not port it.

The alternatives were turned down:

- Streaming every request, as Nemotron 3.5 ASR Streaming does. Haas-ja-v1.5 was trained to recognize whole audio as
  well, which writes another text than a stream, sees every frame of the audio from every frame, and does not compute
  the left context again at every step.
- The window as Haas-ASR's frame counts, `chunk` and `right`. Nemotron 3.5 ASR Streaming already names its chunk in
  milliseconds as `chunk_size_ms`, and OpenAI's options are in milliseconds (`silence_duration_ms`), so a caller names
  every stream's latency in one unit.
- A boolean `streaming` that switches to the checkpoint's window. A caller would set the chunk through a second option
  anyway, and `chunk_size_ms` alone says both that the request streams and how.
- A call that takes a recognition's audio a piece at a time, as `StreamSession` does, is not taken in this decision.
  The C API has no such call for any recognition model, and it is a change of the API of its own; each buffered step
  depends only on the audio up to the end of its right context, so such a call could give the same steps the same
  computation as the audio arrives.

## Consequences

A stream of Haas-ja-v1.5 runs the encoder once per step on the chunk, its right context and up to 5.6 s of audio
before it, twelve and a half steps a second of audio at 80 ms and six and a quarter at 160 ms, so it takes more time than
recognizing the audio whole. A model trained this way
later declares the window in its file and takes the same options.
