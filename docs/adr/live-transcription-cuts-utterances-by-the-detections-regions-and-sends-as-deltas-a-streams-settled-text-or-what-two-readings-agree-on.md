# Live transcription cuts utterances by the detection's regions, and sends as deltas a stream's settled text or what two readings agree on

## Context

`speech asr -`, `speech asr --live` and `speech serve`'s Realtime sessions transcribe speech as it is said. OpenAI's
form for this is a run of events per utterance: `input_audio_buffer.speech_started` and `.speech_stopped` where turn
detection finds them, `.committed`, then `conversation.item.input_audio_transcription.delta` events that only add to the
end of the text, and `.completed`, whose transcript is the whole text. The detection of audio given a piece at a time
gives `speech_detect()`'s regions, each once it is certain, and `speech_detection_speaking()` reports the region under
way and whether it is kept.

Most recognition models take a request's audio whole. The models that take `chunk_size_ms`, Nemotron 3.5 ASR Streaming
and Haas-ja-v1.5, also take audio a piece at a time and settle a text that only grows, which ends as the request's with
the chunk they streamed in
([that record](a-recognition-model-that-takes-chunk_size_ms-takes-audio-a-piece-at-a-time-and-settles-a-text-that-only-grows-to-the-requests-text.md)).
A request of Nemotron always streams, in the chunk its option gives by default. A request of Haas-ja-v1.5 streams only
where it sets `chunk_size_ms`, and otherwise recognizes the whole audio at once, more accurately than its stream.

## Decision

- **One assembly of utterances in `tools/common`**, for the command line and the server. With a detection, the
  utterances are the regions of transcription by regions
  ([its record](transcription-by-regions-recognizes-each-region-where-someone-speaks-alone-in-the-tools-and-joins-the-texts.md)),
  padded and cut as a file's, so that a stream gets the regions and the texts that `speech asr --vad` gets for the same
  audio. Without one, the caller commits.
- **Where the request streams, a delta is what the utterance's stream has settled beyond the deltas before it.** A
  request streams where the model takes `chunk_size_ms` and the option has a value: a default of the model's
  (Nemotron), or one the request or the host's defaults set (Haas-ja-v1.5 given `--chunk-size-ms`). Nothing is read
  again. The stream hears the utterance from its first sample, the padded start of its region with a detection
  or the start of the uncommitted audio without one: it is given the audio the assembly already holds, then the rest as
  it arrives, but not past where the silence under way would end the utterance. The settled text never ends within a
  character, so neither does a delta.
- **Where it does not, a delta carries the beginning that two readings in a row agree on**, beyond what the deltas
  sent: while an utterance goes on, its audio from its start is recognized again, and two readings agree on the code
  points both begin with, back to the end of a word both have whole where the script puts spaces between words, and,
  where that is all of the later reading, back to the last mark or space before its end, since the end of the audio
  closes whatever was said last.
- **The completed event carries the recognition of the whole utterance with the request's options**, which may differ
  from the deltas. A stream's end is that recognition, so where the stream heard the utterance's samples and nothing
  else, the commit gives the stream the samples it lacks and ends it, rather than computing the same recognition again.
  An utterance enhanced first, cut before audio its stream was given (by `max_speech_duration_s` or by a commit), or
  whose stream lost a push, is recognized whole.
- **A stream is given the audio as it comes, though `max_speech_duration_s` may still cut the region before it.** The
  detection cuts speech longer than the longest region only once the speech has lasted that long, at its longest pause,
  which may lie seconds before. The deltas of a region cut so may then carry text past the cut, which its completed
  transcript leaves to the next utterance, as readings' may. Every other region ends its padding after its speech,
  since the speech after it starts at least the ending silence later, and the stream is given no audio past that end,
  so its deltas are a beginning of its completed transcript.
- **Readings and pushes run as often as the machine allows, with no setting**: once the previous reading has ended and
  at least 0.2 s of new audio has come, the next reading starts; a stream is given whatever audio has come each time the
  assembly's thread is free. A reading under way when its utterance ends is cancelled; a push is not, and computes only
  the chunks its audio completes.
- **While the silence that would end an utterance goes on, one reading reads it to the end its region takes, and the
  commit of a region of the same samples completes with that reading's text** in place of a recognition of its own,
  since the samples, the request and the draft are those the commit's recognition would have. A streamed utterance needs
  no such reading.
- **A stream takes its place among the host's requests at each push and at its end**, as a reading does, after the
  utterances committed before it, on the model it started on, which it keeps until it is freed. A stream whose model the
  host no longer holds (the page replaced it) is dropped, at the next push or within 0.2 s on the server, and the
  utterance streams again from its start on the model held next.
- **A region the detection drops, a buffer cleared and a request changed by `session.update` drop the stream**; a
  commit takes it into the completion, which ends it or frees it.
- **Enhancement applies to the completed recognition alone**: the detection and the stream hear the audio as it
  arrives.
- **A stream that cannot start or fails fails its utterance**, with the library's error, as a recognition that fails
  does, so that an option a stream refuses fails the utterance. `speech asr` starts a stream before any audio where
  the request streams, so that it refuses such options at once.
- **Speech started is given once the detection says the region under way is kept**, with the defaults 0.26 s after the
  speech begins, so that every speech started is followed by its speech stopped and its commit.
- **No audio is ever dropped to bound memory.** A host bounds the audio the assembly holds, at 25 MiB of 16-bit PCM:
  `speech serve` refuses an append past it, `speech asr -` stops reading stdin until the recognitions catch up, and
  `speech asr --live`, whose microphone cannot wait, ends with `out_of_memory`.
- **A detection model runs on the CPU with one thread** wherever it is loaded beside another model, whatever `--device`
  and `--threads` say, so that a file and the same audio streamed are cut on one device into the same regions.

The alternatives were turned down:

- Giving a stream only the audio its region is sure to keep. Until a region ends, `max_speech_duration_s` may still cut
  it at the longest pause so far, so after any pause of 98 ms or more the stream would wait for a longer pause or the
  end of the speech, and the deltas of most utterances would come with their commit.
- Cutting a region where its stream has heard to, rather than at its longest pause. The regions would differ from the
  ones `speech asr --vad` cuts the same audio into.

- Reading a request that streams again and again, as any other. Each reading computes the whole utterance again, where a
  stream computes each chunk once and settles text that never changes.
- Streaming every request of a model that takes `chunk_size_ms`, Haas-ja-v1.5's without the option among them, in its
  stream's default chunk, with the recognition of the whole audio at the commit. Its deltas came later than its
  readings' (below): each chunk waits for its right context of 640 ms, where a reading of the whole utterance outpaces
  the speech on the M5. A request asks for a stream by its chunk, as a request of a file does.
- A recognition of the whole utterance where the stream's end is the same recognition. It computes the utterance twice.
- Going on with readings, or with a stream without the options it refuses, where a stream of a request that streams
  cannot start. The utterance would be heard otherwise than it was asked, without a word of it.
- Speech started when `speech_detection_speaking()` first reports the region, 0.2 s sooner. A noise shorter than
  `min_speech_duration_ms` would start an item that is never committed, which a client that waits for each item's
  completion waits for forever, or else be committed and recognized as words.
- Readings at a fixed interval. It wastes time on a fast machine and falls behind on a slow one.
- The commit's recognition run only once the utterance is committed. The region's audio is all there once the silence
  after its speech has lasted its padding, 200 ms before the commit with the defaults, which the recognition would wait
  out.
- The last reading's text as the completed transcript. Its audio runs into the silence beyond the region's end, so its
  text could differ from a file's.
- Each reading's whole text as it comes, or the difference from the reading before. A delta cannot take back text, and
  each reading rewrites the end of the one before, which the end of its audio cut.
- One delta of the whole text once the utterance is recognized. No text comes while someone speaks.
- A delta for each segment or token of a recognition. The library gives them all when the recognition ends, so they
  would add events without arriving sooner.
- The detection on the recognizer's device. Metal took four times as long for pieces of 20 ms, and a file and a stream
  detected on different devices could be cut into different regions.

## Consequences

`measure/live_latency.py` on an Apple M5 (2026-11-22), FLEURS ja_jp and en_us test clips over `/v1/realtime` with
`server_vad`'s defaults, Qwen3-ASR Q8_0 on Metal and Silero VAD on the CPU: the commit comes 0.58 to 0.60 s after the
end of speech, and the completed transcript 0.58 to 0.59 s after it with the 0.6B model and 0.62 to 0.66 s with the
1.7B (medians). Every completed transcript was the recognition of the same samples sent as a file.

The same measure on an Apple M5 (2026-12-19), three sessions of FLEURS ja_jp test clips sent in chunks of 100 ms, Q8_0
on Metal, medians (p90) of the utterances the detection did not cut, read again against streamed: Nemotron 3.5 ASR
Streaming at its 1.12 s chunk gave its first text 0.95 (1.09) s against 0.86 (0.94) s after the speech began, its deltas
trailed the speech by 0.54 (0.87) s against 0.57 (0.80) s, and its completed transcript came 0.61 (0.65) s against 0.64
(0.69) s after the speech ended, since the stream ends at the commit. Haas-ja-v1.5, streamed at 160 ms with 640 ms of
right context and completed by its recognition of the whole audio: first text 0.82 (1.13) s against 1.20 (1.35) s,
deltas 0.36 (0.71) s against 1.04 (1.34) s behind, completed 0.61 (0.65) s either way. Every completed transcript was
the recognition of the same samples sent as a file. The lag of the deltas takes the text to be said at an even pace.

A beginning that two readings agree on and a later reading changes stays in the deltas until the completed event
replaces it. Where the final text goes on from what they gave, one more delta gives the rest before the completed event,
so that the deltas join into the text.
