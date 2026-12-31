# A recognition model that takes chunk_size_ms takes audio a piece at a time, and settles a text that only grows to the request's text

## Context

Live transcription (`speech asr --live`, `speech asr -` and the server's Realtime sessions) recognizes each utterance
of most models again from its start as it grows and sends as deltas what two readings agree on. Some models stream
instead, and write tokens that nothing after them changes: Nemotron 3.5 ASR Streaming, a cache-aware model that always
streams chunk by chunk, and Haas-ja-v1.5, which streams by Haas-ASR's buffered steps when a request sets
`chunk_size_ms`. chibi-asr-v2 streams by beam search, whose hypotheses can still change
([a record of its own](a-stream-that-decodes-by-beam-search-settles-the-text-every-hypothesis-shares-and-stays-late-rather-than-change-a-text.md)).
A request gives them its whole audio at once, so a caller cannot read their text while the audio arrives. The C API
already takes the audio of a detection, a diarization and an enhancement a piece at a time.

Haas-ASR's `StreamSession` takes the same buffered steps as `transcribe_streaming()`, though the latter adds a chunk of
silence after the audio: the silence only lets the buffer reach a last step, and that step hears the audio alone.
Pushed in pieces of 160, 1,000 and 5,920 samples, a session ended with `transcribe_streaming()`'s text on four
utterances at 160/640 ms and 80/0 ms, and its text grew by prefixes (Haas-ASR e2f2f77, CPU, 2026-12-18).

## Decision

- **`speech_transcription_start()`, `_push()`, `_end()`, `_text()`, `_result()` and `_free()`**, the shape of the
  detection's calls, recognize audio that arrives a piece at a time, at any rate the library resamples.
- **Which models**: those that take `chunk_size_ms`. Any other recognition model, and a model of another task, is
  `unsupported` at the start, so that a caller tells from the model information alone whether a model streams.
- **The chunk** is the request's `chunk_size_ms`, or else the model's: Nemotron's default, and for Haas-ja-v1.5, whose
  requests have no default chunk because a request without one recognizes the whole audio, the chunk of its
  checkpoint's window (`fastconformer.unified.chunk`, 160 ms), with the request's or the default `right_context_ms`.
- **Equality**: once the audio has ended, the result is `speech_transcribe()`'s for the same audio and options with
  `chunk_size_ms` set to the chunk the transcription streamed in, byte for byte, text, languages, tokens and segments
  with their times, however the audio was cut. A request of a model that streams runs the same stream, given all of its
  audio at once.
- **What settles**: each step or chunk is computed once the audio it depends on has arrived and the audio after it says
  it is not the last, and its frames go to a greedy decoding that continues its state from one push to the next and
  never looks past the frames it has. The text read between pushes is the text of the tokens decoded so far, less an end
  that a later token may still change: bytes of a character not yet whole, a space that a punctuation mark after it
  removes, and the start of a language tag that Nemotron's text drops with the space before it. Each text is a prefix
  of every later one and of the result's.
- **The decoding's frames depend on the audio alone.** The RNN-T's greedy decoding evaluates the joint at a run of
  frames at a time, and its runs are cut where the frames given end; the encoder gives a streaming model's frames chunk
  by chunk, so its runs end at chunk boundaries whether the audio comes whole or in pieces, and the graphs whose
  rounding may decide a near tie are the same either way. TDT's decoding reads one frame at a time.
- **`keywords`** settle as Haas-ASR's `StreamGuard` settles them, from the decodings without and with the keywords
  after each step
  ([a record of its own](haas-settles-keywords-in-a-stream-as-haas-asrs-streamguard-from-two-decodings-of-each-step.md)):
  the settled text is the guard's, which only grows, and the result is the request's text with the same keywords.
  `transcript_mode`, `voice` and `timestamps` apply as in a request.
- **No API version is raised** beyond the 4.8 this release already adds.

The alternatives were turned down:

- A text that may change, as the deltas of two readings do. The models write final tokens, and a caller that shows or
  sends the text would have to diff and retract it.
- Waiting for each run of the RNN-T's decoding to fill before deciding it, so that a request of the whole audio kept
  runs across chunks. A token after silence, where runs reach 64 frames of 80 ms, would wait up to 5 s.
- Deciding runs by the frames a push happens to bring. The graphs' sizes, and so a near tie, would depend on how the
  caller cuts the audio.
- `transcribe_streaming()` and `StreamSession` as two behaviors. They take the same steps, and speech.cpp's requests
  already give `transcribe_streaming()`'s text.
- A transcription of any recognition model, by recognizing what has arrived again at each push. That is what live
  transcription does in the tools, and it gives no text that only grows.

## Consequences

A Nemotron request's decoding no longer runs across chunk boundaries; its texts on the released files and the dumps
stayed NeMo's. Live transcription streams each utterance through these calls where its request streams, every
request of Nemotron and one of Haas-ja-v1.5 that sets `chunk_size_ms`, with a delta that is the text's growth
([its record](live-transcription-cuts-utterances-by-the-detections-regions-and-sends-as-deltas-a-streams-settled-text-or-what-two-readings-agree-on.md)).
