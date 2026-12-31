# chibi-asr-v2 runs its package's recognize() and Stream, with the package as the reference and its beam search by default

## Context

chibi-asr-v2 is Simulacra's Japanese recognizer of 25M parameters: icefall's Zipformer2 with causal convolutions, a
stateless predictor over two tokens and a joiner, over 4,935 tokens of which six are fillers written whole. It was
trained both to hear a whole utterance and to hear 320 ms at a time with 2.56 s of left context, and it comes with a
Python package that says what the model computes: `recognize()` for whole audio, `Stream` for audio as it comes, greedy
search and modified beam search with a penalty of the blank chosen for each width and context, a dictionary of words and
a switch for the fillers. It adds the log-mel of 430 ms of silence after a recording, so that the encoder's last frames
hear all of it. After a whole recording it adds 80 ms more, which the encoder computes as the padding that followed the
shorter utterances of a training batch: no frame attends to them, and they are zeros to the convolution modules. It has
no limit on the length of the audio, and attention over a whole recording takes memory with the square of its length.

## Decision

- **chibi-asr-v2 is a family of its own**, `src/families/chibi-asr-v2/`, which shares the stateless decoder, its greedy
  decoding and its place on the CPU, and the Zipformer's convolutions and changes of rate, with Kanaria in `src/common/`.
- **The reference is the package at a pinned commit** on the released checkpoint, whose two files are checked by their
  SHA-256. Each stage of `recognize()` and of each chunk of `Stream` is dumped, and the tokens of every width, whole and
  streamed, with and without words, compare exactly. The clips are synthesized with macOS's voice Kyoko, so that the
  dumps hold no person's speech.
- **A request recognizes whole audio, and streams with `chunk_size_ms`**, whose one value is the chunk of the checkpoint,
  320 ms, as Haas-ja-v1.5, the other model trained both ways, takes it.
- **The default is the package's**: beam search with 8 hypotheses and the fillers written. `decoding` `greedy` is its
  search of width 1, and `beam_size` chooses among the widths above 1 that the checkpoint has a penalty for; any other
  width is refused, naming those it has.
- **`keywords` are the package's dictionary**, a word a line, scored by `keywords_alpha` or else by the score the
  development sets chose for the width. For greedy search they chose none, so a request with `keywords` there says one.
  The words are part of the search that writes the tokens, so `timestamps` goes with them, unlike Haas's.
- **`transcript_mode` `clean` drops the fillers the package drops**: the filler tokens, and a filler spelled in
  characters at the start of the text, after a filler it drops, or after 、, 。, ？ or ！, the marks the checkpoint's
  `filler_before` gives. It changes nothing else.
- **The decoding computes on the CPU by default in every weight type.** Its matrices are 256 wide and a step reads one
  frame, which the CPU computes in less time than a round trip to a GPU: on 43.8 s of audio in F32 on an Apple M5, 70 ms
  against 127 ms on Metal greedily, and 180 against 460 ms with a beam of 8.
- **Audio over 60 s is cut into chunks of at most 60 s**, each ending at the quietest 0.1 s of its last 5 s
  (`src/common/energy-split.h`), each recognized as a whole utterance with the silence and the padding after it, and the
  chunks' texts are joined without a space. The lengths are keys of the file. On three shuffled joins of 60 synthesized
  sentences, 241 s each, in F32 on Metal, chunks of 60 s gave a CER of 5.55% greedily and 5.66% with a beam of 8 at a
  peak of 0.40 GiB, of 20 s 5.85% and 5.87%, of 30 s 5.52% and 5.71%, and of 120 s 5.92% and 6.08%. A stream is not cut:
  its context is bounded.
- **A file of Q6_K or Q5_K holds the decoder's and the joiner's matrices in Q8_0**, 2.8 MB of it, as Kanaria's do. Of 288
  texts of synthesized speech on Metal, a Q6_K file then writes 273 as F32 does rather than 265, for 0.6 MB more, and a
  Q5_K file 273 rather than 247, for 1.0 MB more.
- **A Q4_K file holds them in Q4_K.** Over a quarter of the weights are in rows no K-quant holds and stay Q8_0 already.
  With these matrices too, Q8_0 would hold most of the file's bytes, and `speech quantize` writes no file that is mostly
  of a type its name does not give. Q5_K is close to that bound, 10.1 MB against 10.0 MB in Q8_0, so that the encoder's
  projection for the joiner stays in the file's type: with it in Q8_0, a Q5_K file would be refused as well.

The alternatives were turned down:

- Refusing audio over a length. Kanaria and Cohere Transcribe take a recording of any length by the same cut.
- Streaming long audio rather than cutting it. A stream hears nothing of what follows: 6.92% on the same three joins.
- Leaving out the padding after a whole utterance. Of 120 stretches of silence and faint noise, the beam search of 8 then
  gives none a text, where with the padding it gives 80 a short one such as あっ。. But it is not what the package
  computes, which keeps the padding for what it gains on speech and says to give `recognize()` speech alone, and two of
  the eight clips of the reference lose their last 。.
- Greedy decoding as the default. The beam search costs little here, 4.0 against 2.9 ms a second of audio in Q8_0 on
  Metal, and it is what the package runs unless told otherwise.
- Taking any `beam_size`. The blank's penalty was chosen for each width, and no value is known for the others.
- A score of speech.cpp's own for words in greedy search. The development sets gave greedy search none, because a bonus
  that later turns out wrong cannot be taken back there.
- Readings after "=" in `keywords`, as Haas takes them. The search follows the characters of the text, and nothing in
  the model knows a reading. The vocabulary has no "=", so a keyword with one is refused rather than searched as it is.

## Consequences

A request without options gives the package's `recognize()` for audio of up to 60 s, and one with `chunk_size_ms` its
`Stream` for audio of any length. Longer whole audio gives a text of speech.cpp's own cut. The files take 20 to 51 MB, so
that the catalog can offer the model where the larger recognizers do not fit.
