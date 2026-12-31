# A stream that decodes by beam search settles the text every hypothesis shares, and stays late rather than change a text

## Context

A transcription's text between pushes only grows
([the record](a-recognition-model-that-takes-chunk_size_ms-takes-audio-a-piece-at-a-time-and-settles-a-text-that-only-grows-to-the-requests-text.md)).
The greedy decodings of the other streaming models never take a token back. chibi-asr-v2 streams by beam search by
default, and the best hypothesis after one chunk can lose to another after the next, so that its text can change. The
model's package gives the best hypothesis after each chunk and lets it change.

## Decision

- **The settled text is that of the tokens every hypothesis of the beam starts with.** No audio to come can change
  them, since every later hypothesis goes on from one of these. A token's text is settled whole, as each token is a
  character or a filler.
- **The result is still the best hypothesis of the whole stream**, the package's text, which the settled text is a prefix
  of.
- **The lag is said, not hidden**: on eight clips of 1 to 44 s in F32, the settled text trailed its audio by 0.30 s on
  average and 0.43 s at the most greedily, by 2.6 and 8.7 s with a beam of 4, and by 5.3 and 12.6 s with a beam of 8.
  The model's page points live transcription to `decoding` `greedy`.
- **A live transcription without `chunk_size_ms` recognizes each utterance again as it grows**, as for every model whose
  request does not stream, and its final text is that of the whole utterance.

The alternatives were turned down:

- The best hypothesis so far as the text. A caller that shows or sends the text would have to diff and retract it, and
  the server's deltas can only add.
- Cutting the hypotheses that disagree with the best after a set time, which bounds the lag. It is another search than
  the package's, whose text the stream would no longer end with.
- Greedy decoding as the default of a stream alone. The same request would decode in one way whole and in another
  streamed, and the package streams by beam search too.

## Consequences

A client of a stream by beam search may get its first words with the end of a short utterance. A text that may change,
given beside the settled one, would need a function of its own in the C API.
