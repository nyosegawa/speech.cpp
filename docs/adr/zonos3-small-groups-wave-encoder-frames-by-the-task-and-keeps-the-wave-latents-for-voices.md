# ZONOS3-Small groups wave encoder frames by the task and keeps the wave latents for voices

## Context

Zyphra's native checkpoint at 39209811e793 has a wave encoder and a codec encoder. The two ways of reading
audio yield different inputs to the reference compressor. Its projection has room for eight frames per row.
The default in the transcription prompt builder is also eight. The engine overrides that default with the
checkpoint's `refcomp_x_asr`, four on this checkpoint. Voice references use two. Both tasks use the same
bidirectional encoder and the same projections.

## Decision

Use the wave encoder for both tasks, as `Engine.encode_context` does for this checkpoint. Keep each reference's
float32 frames separately, bound to the wave encoder, with its optional transcript. Round the frames through
bfloat16 at the input of the reference compressor, even in a float32 check. Group frames within each clip,
padding every group to the projection width. Read the group sizes from the checkpoint.

A synthesis takes the text and its inline tags, the references in speaker order or no reference, and
`instructions` for the voice and delivery. The reference audio and text belong to the voice. The sampling
options are `temperature`, `top_k`, `top_p`, `repetition_penalty` and `seed`. A speech length limit is in seconds. A single
decoder holds up to 256 frames. Each extra guidance scale needs another independent sequence of the language
model, so this CPU implementation decodes the conditioned sequence alone. The optional external text normalizer,
incremental text input and conversation history are outside this request. The model has no speed control.

A recognition takes `prompt` for preceding words and `instructions` for the transcript, including descriptions
of the delivery and background. The model handles these as separate inputs. Speaker labels and pause marks
exclude each other. The live program takes neither and has no earlier-text context. The model has no time
alignment for its speaker tags, so the API cannot report timed speakers. A request with `chunk_size_ms` and
a transcription fed a piece at a time use the same stream, with the server's 100 ms minimum final clip. The text sampler defaults
to greedy decoding. Transport fields (model, stream format, audio format and sample rate) belong to the caller.
Translation, audio chat and tools have no role in either task.

Each file serves one task. Both keep the entire pinned Q4_0 backbone with its two output heads. Only synthesis
uses the ZAC decoder. Neither the codec encoder nor the auxiliary training teacher participates in this path.
The CPU maps the weights directly so that a host with less RAM than the file can page in the experts it needs.
This prequantized checkpoint does not supply the float32 experts from which to quantize other weight types.

The alternatives were turned down:

- Reading audio through the codec encoder and dequantizing codes. The native engine takes that path only for a
  checkpoint without the wave encoder. The dequantizer weights have no part in either input here.
- Keeping only projected rows for a voice. They depend on the language model's compressor and the grouping of
  its prompt, and would bind a voice to weights beyond the wave encoder.
- Joining the references before encoding them. The bidirectional attention would carry one speaker into the
  next and their final groups could share frames.
