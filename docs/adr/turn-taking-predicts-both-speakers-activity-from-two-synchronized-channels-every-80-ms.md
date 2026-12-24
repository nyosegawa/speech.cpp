# Turn taking predicts both speakers' activity from two synchronized channels every 80 ms

## Context

MaAI VAP v3 assigns a probability to each of 256 patterns of activity across two speakers and four future
intervals. A pause can lead either to the same speaker continuing or to the other taking the turn. Summing the
probabilities over each speaker's active patterns also describes overlap, which a single choice of next speaker loses.

## Decision

Turn taking has a task of its own. Each push gives both speakers' samples at once, in order, at 16 kHz.
A recording goes through the same stream. A complete 1,280-sample frame gives the time at its end, the two VAD
scores, each speaker's activity in each bin and the two pairs of summaries MaAI names p_now, p_future,
p_bins_now and p_bins_future. A caller that wants fewer fields can ignore the rest. A final partial frame gives
no prediction, as in MaaiBatch. The caller decides whether to interrupt or speak.

Size, language and noise training (mc) select weights and so belong to the file. The model fixes frame_rate and
context_len_sec. MaAI's cache paths, downloads, ONNX graph options, thread and device settings describe the
runtime. The converter takes the pinned files, and speech.cpp uses its usual device and thread settings.
Mimi provides continuous features before downsampling, quantization and decoding, so the file omits those stages.
Nemotron supplies the speech encoder alone. MaAI already supplies the projected keys for each relative position
in its streaming state, so the file needs neither the position projection weights nor the ASR decoder.
The large model consumes only the BOS and streaming pad embeddings. Its GGUF keeps those rows and the LoRA
projections. The unused vocabulary rows, output token head and final language model norm cannot affect any
prediction because the features come from the decoder blocks before the final norm.

The alternatives were turned down:

- Detection returns regions of speech in one signal. Mixing the inputs loses which speaker owns each channel.
- Dialogue generates a reply. A predictor instead needs the caller's actual playback, including pauses and interruptions.
- Pushing each channel separately leaves the library to guess how much silence to insert when one input runs late.

## Consequences

The caller aligns input and playback, supplying zeros during silence, and keeps the two channels in the same order
throughout the conversation. One stream owns the encoder states and the attention history for that pair.
