# Haas-ja-v1.5 takes its styles of text as transcript_mode, verbatim and intended

## Context

Haas-ja-v1.5 writes either what was said, fillers and restarts included, or what the speaker meant, without them.
Haas-ASR calls the setting `mode`, with the values `verbatim`, its default, and `intended`. The model holds a learned
vector for each mode but the default, which Haas-ASR's `ModeTransducerModel` adds to the prediction network's input at
every step of the decoding, the blank it starts with included; the default's vector is zero. The encoder's output is the
same in every mode.

speech.cpp already has `transcript_mode`, a string whose choices each model declares, for Cohere Transcribe 2.0's
`verbatim` and `clean`. OpenAI's transcription has no field for a style of text.

## Decision

- **The request option `transcript_mode`**, its choices the file's modes under Haas-ASR's names, `verbatim` the default,
  taken by a model whose file holds modes. Haas-ja-v1.0 and its dialogue fine-tune hold none and refuse it.
- **The file holds the modes' names, the default first, and the vector of each other mode**, and each step of a decoding
  in a mode adds the mode's vector to the embedding of its label, as Haas-ASR's hook does. A request in the default mode
  computes the graph of a model without modes.
- **A mode applies to every decoding of the request**: with keywords, both the plain and the boosted decoding take it,
  as Haas-ASR's `transcribe()` sets the mode around both.

The alternatives were turned down:

- An option of its own named after Haas-ASR's `mode`. It would be a second option for the same choice, which a caller
  would set differently for each model, and `mode` names nothing a reader of a request can tell apart from the
  streaming and guidance modes other models take.
- `clean` for Haas's `intended`, so that one value means one style in every model. The two models were trained to
  different styles, and a value under another name than its model's documentation gives would have to be translated
  by every caller who reads that documentation.
- Folding the vector into the embedding table once per mode, as Haas-ASR's fast path does. It holds a second table of
  the vocabulary for each mode, in the file's weight type, and a quantized table plus a vector is not the quantized sum.

## Consequences

A model with modes keeps a prediction network and decoders for each mode, which share the weights. A caller that sends
`transcript_mode` names the style in the model's own words, read from the model's information.
