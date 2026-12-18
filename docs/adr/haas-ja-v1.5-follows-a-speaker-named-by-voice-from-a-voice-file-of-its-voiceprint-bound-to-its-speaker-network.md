# Haas-ja-v1.5 follows a speaker named by voice, from a voice file of its voiceprint bound to its speaker network

## Context

Haas-ja-v1.5 has a focus mode: Haas-ASR's `transcribe(..., speaker=voiceprint)` follows one speaker in noise and under
other talkers. The voiceprint is 192 numbers of unit length that the model's own speaker network, ReDimNet2, makes of an
enrollment, 0.5 to 60 s of the speaker alone. A linear layer turns it into gamma and beta, and the first conformer
layer's input x becomes x + x * gamma + beta, in float32. Without a voiceprint the model is its plain encoder and
decoder. Haas-ASR's demo makes the voiceprint once and sends it with each later recording.

On an Apple M5 the speaker network takes 0.20 s for 10 s of enrollment on Metal and 1.05 s on the CPU, and 1.42 s and
7.7 s for 60 s, with 1.42 GB of peak memory on the CPU (2026-12). speech.cpp already names the voice a model speaks or
converses in with the request option `voice`, from voices added with `speech_voice_add()` as a voice file or a WAVE
file, which `speech voice` makes once.

## Decision

- **The speaker is a voice, and a recognition request names it with `voice`.** A request without one follows no speaker
  and computes the graph of the model without focus mode.
- **A voice file holds the voiceprint**, not the enrollment, with each recording's length and the SHA-256 of the
  speaker network that made it. `speech_voice_add()` also takes a WAVE file, which the speaker network turns into a
  voiceprint as the voice is added.
- **It binds to `fastconformer.speaker.sha256`**, which the converter computes over the checkpoint's speaker network as
  it is, as Haru's and Irodori-TTS's codecs are hashed. Every weight type of Haas-ja-v1.5 takes the voice, and so would a
  later model with the same speaker network; a model with another refuses it.
- **Several recordings make one voiceprint**, the mean of theirs brought to unit length, as `embed_speaker()` says to
  combine them. A loudness is refused: the speaker network normalizes its audio itself.
- **The FiLM stays in F32 and the speaker network's matrices in F16 in every weight type.** Haas-ASR keeps both in
  float32 when it casts the model. With the network's matrices in Q8_0 the voiceprint's cosine to Haas-ASR's fell to
  0.9995 on the CPU, where F16 keeps it at 0.999995.
- **Whether a model takes voice files is a fact of its file.** The family makes voice files, and a FastConformer file
  without a speaker network (Haas-ja-v1.0, Parakeet, ReazonSpeech) names no hash and refuses voices and `voice`.

The alternatives were turned down:

- The voiceprint's 192 numbers as a request option, as the demo sends them. The vocabulary has no option of a list of
  numbers, the worker and the server would each carry one, and a caller would make the voiceprint with a call of its own
  where voices already have one.
- An enrollment with each request. Each request would run the speaker network again, up to 1.4 s on Metal.
- Binding to the checkpoint's repository and revision, as an Irodori-TTS embedding binds. The voiceprint depends on the
  speaker network alone, and a URL says nothing of the weights.
- No binding, as Haas-ASR has none. A voiceprint of another network would steer the FiLM without a word.

## Consequences

A caller makes a voice once and adds it at start, as for a synthesis voice. The Realtime session and the page's
transcribe panel name no voice.
