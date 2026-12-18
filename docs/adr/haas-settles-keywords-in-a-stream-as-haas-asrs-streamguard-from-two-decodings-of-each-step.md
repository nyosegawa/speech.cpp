# Haas settles keywords in a stream as Haas-ASR's StreamGuard, from two decodings of each step

## Context

A recognition with keywords decodes the encoder's output twice, without the keywords and with them, and Haas-ASR's
`choose()` keeps the plain text where the audio has no speech and otherwise the boosted text, guarded, with each keyword
in its written form ([the vocabulary's record](haas-takes-haas-asrs-custom-vocabulary-through-the-request-options-keywords-keywords_alpha-and-keywords_guard.md)).
The choice compares the two texts whole, and the written forms are found across them, so a text chosen from part of a
stream can change once more of it is decoded.

Haas-ASR 1.5 streams with a vocabulary (`transcribe_streaming(..., vocabulary=)` and `StreamSession`): each buffered step
decodes its frames twice from its one encoder pass, and `boosting.StreamGuard` settles the text after each step. It
settles the part of each decoding not yet settled up to the latest point where the two agree, by three characters at
least after a difference, but never past a word that may have begun and not finished (`Vocabulary.unfinished()`), a
character still being decoded, or into a word found or a run of Latin or katakana letters. That part is chosen as a
whole recording is, and never changes; the end of the stream settles the rest. Whether there is speech is
`has_speech()` of the audio from the last sample a step heard to the end of the step's buffer, until a step finds it.

## Decision

- **A stream with keywords is Haas-ASR's**: a request with `chunk_size_ms` gives `transcribe_streaming()`'s text with
  the vocabulary, and a transcription of audio given a piece at a time settles `StreamGuard`'s text after each step,
  which only grows, and ends with the request's text. Both decode each step twice from one encoder pass.
- **The guard's rules are code**, the three characters of agreement among them, as the offline guard's limits are: they
  compare two texts whatever model wrote them. The file holds nothing more.
- **`keywords_alpha` and `keywords_guard` apply as in a whole recording.** With `keywords_guard` false, the end still
  waits while a keyword may be starting, as Haas-ASR's `StreamGuard` waits whatever its guard.
- **Speech is heard step by step, as Haas-ASR hears it**: a stream whose speech is too quiet in each step's new audio
  is not boosted, even where `has_speech()` of the whole recording would find speech across two steps' audio.
- **A stream with keywords gives its text alone.** `timestamps` with keywords is refused, as in a recognition of the
  whole audio, and the result has no tokens.

The alternatives were turned down:

- Refusing keywords in a stream. A live caller with names to listen for would have to recognize each utterance again
  once it ended, and get another text than Haas-ASR's stream.
- The boosted decoding alone, settled as its tokens come. Its text is not Haas-ASR's: boosting writes keywords where
  nothing was said, which the plain decoding and the guard take back.
- The plain decoding's text settled as it comes, and the keywords chosen once the audio has ended. The text would
  change at the end, where a caller has already shown or sent it.
- `choose()` of both decodings so far after each step. A later step can change what an earlier one chose, so the text
  would not only grow.

## Consequences

A step with keywords decodes twice, and the end of the settled text can trail the stream without keywords by a word or
more where the two decodings disagree, until they agree again or the audio ends. The boosted decoding meets near ties
the plain one does not, which a GPU's rounding can decide the other way: of 102 dumped streams of Haas-ja-v1.5 in F32,
all gave Haas-ASR's texts after every step on the CPU, and one at alpha 6 parted on Metal, where NeMo's log-probabilities
of two durations were -0.9609 and -0.9610 (2026-12-19).
