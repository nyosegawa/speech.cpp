# MaAI VAP v3

[MaAI VAP v3](https://github.com/MaAI-Kyoto/MaAI/blob/4d7077e01471329ef508ce8398ce210817b23149/readme/vap_v3.md)
predicts which of two speakers will speak next. Its prediction network attends to a rolling window of 30 seconds.
The encoders can retain information from earlier in the conversation.

## Audio

Give each speaker a separate, synchronized mono WAVE file at 16 kHz. The two files must have the same number
of samples. In a call with an assistant, put the microphone on channel A and what actually played on channel B.
Include silence on each side so that playback interruptions and pauses stay aligned.

```sh
speech vap vap-medium-mc-jp-kyoto microphone.wav playback.wav
```

The [command line](../cli.md#speech-vap) writes a JSON object for each complete 80 ms frame. The
[C API](../c-api.md#turn-taking) and the [worker](../worker.md#turn-taking) give predictions as the samples
arrive. The [server](../server.md#turn-taking) takes a pair of recordings.

## Reading a prediction

The first result arrives after 1,280 samples per channel. The model uses only samples through the end of that
frame. A final partial frame gives no result. In each array the first entry describes A and the second describes B.

| Field | Meaning |
|---|---|
| `time_sec` | The end of the input frame in seconds, starting at 0.08. |
| `vad` | Each speaker's probability of speaking in the current frame. |
| `p_now` | Relative activity over the next 720 ms. |
| `p_future` | Relative activity from 720 ms to 2.4 seconds ahead. |
| `p_bins` | Four activity probabilities per speaker, for 0–240, 240–720, 720–1,440 and 1,440–2,400 ms ahead. |
| `p_bins_now`, `p_bins_future` | The means of the first and last two bins respectively, for each speaker. |

MaAI normalizes the two speakers' scores in `p_now` and `p_future` across speakers. During silence, one speaker
can still have the higher score even when both are unlikely to speak. Check `p_bins_now` for the individual
probabilities. The application decides whether to wait, reply or interrupt.

## Models

Each file combines one checkpoint with all the encoders it needs. The language and noise training are fixed in
that file. MC means trained with noise. The table lists the published checkpoints.

| Size | Encoder | Japanese (`jp`) | Kyoto Japanese (`jp_kyoto`) | English (`en`) |
|---|---|---|---|---|
| small | CPC | standard, MC | standard, MC | — |
| medium | Mimi | standard, MC | standard, MC | standard |
| medium+ | Mimi and Nemotron | standard, MC | standard, MC | standard, MC |
| large | Voxtral Mini 4B Realtime | standard | standard | standard |

The first three sizes use F32 weights. Large also allows F16 for the Voxtral matrices. The medium+ and large
models compute log-Mel features on the CPU. In addition to the weights, large reserves about
4 GiB per conversation for the encoder history of both speakers.

## Downloading Kyoto Japanese models

The first use of a catalog name downloads one [converted GGUF](https://huggingface.co/sakasegawa/vap_jp_kyoto-GGUF).
For example, start with `vap-medium-mc-jp-kyoto` for a conversation in a noisy room.

| Size | Standard | Trained with noise |
|---|---|---|
| medium | `vap-medium-jp-kyoto` | `vap-medium-mc-jp-kyoto` |
| medium+ | `vap-mediump-jp-kyoto` | `vap-mediump-mc-jp-kyoto` |
| large | `vap-large-jp-kyoto` (F16) | — |

The other checkpoints require local conversion. The download excludes small because the redistribution
terms for the pretrained CPC weights are unclear. The large F16 file trades precision for memory.
Against MaAI's F32 predictions on six 80 ms frames of the Japanese sample, the maximum absolute difference
was 0.000744 on an M5 CPU, 0.000361 on Metal and 0.000478 on Vulkan via MoltenVK.
Use local F32 conversion for the closest match on the CPU.

## Converting a checkpoint

Use a checkout of [MaAI](https://github.com/MaAI-Kyoto/MaAI) at `4d7077e01471329ef508ce8398ce210817b23149`
to produce reference predictions. Conversion itself takes the weights directly. With [uv](https://docs.astral.sh/uv/)
installed, run these commands in a checkout of speech.cpp.

```sh
cd reference/maai-vap
uv run --locked python convert.py --help
uv run --locked python convert.py ./out/weights vap_v3_small_mc_jp_kyoto ./out/models
speech vap ./out/models/MaAI-VAP-6.0M-small-mc-jp-kyoto-v3-F32.gguf microphone.wav playback.wav
```

Use the checkpoint name without the `.pt` extension. The converter verifies the downloaded files before reading
them. In a checkpoint name, medium+ is written `mediump`.

## Licenses

The [Kyoto checkpoints](https://huggingface.co/maai-kyoto/vap_jp_kyoto) carry the MIT license.
The [Japanese](https://huggingface.co/maai-kyoto/vap_jp) and [English](https://huggingface.co/maai-kyoto/vap_en)
checkpoints carry CC BY-NC-ND 4.0. The encoders have their own terms. See
[MaAI's list of sources](https://github.com/MaAI-Kyoto/MaAI/blob/4d7077e01471329ef508ce8398ce210817b23149/readme/vap_v3.md#files).
