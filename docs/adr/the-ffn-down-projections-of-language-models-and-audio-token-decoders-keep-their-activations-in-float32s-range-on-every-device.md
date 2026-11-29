# The FFN down projections of language models and audio-token decoders keep their activations in float32's range on every device

## Context

Metal's matrix kernel for many rows, `kernel_mul_mm`, stages the activations of every matrix type but BF16 in half
precision; Vulkan's matrix shaders do the same on every GPU with fp16, outside its q8_1 kernels, which a GPU with
NVIDIA's cooperative matrix 2 does not take, so that an RTX 2080 stages even a Q8_0 matrix's activations in half; and
the CPU converts the activations of an F16 matrix to F16 and, on NEON with FP16 arithmetic, sums the products in half
precision. The kernels of one row to a few, which every request's decoding steps take, read the activations in float. A value past 65504 becomes
inf there, and a graph's logits are no longer finite. ggml keeps a product's activations in their range only where
`ggml_prec_set_src(t, GGML_PREC_F32, 1)` asks for it, on the backends that honor that request.

The inputs of an FFN's down projection, the output of its gated activation, take values that no normalization bounds,
and in a transformer pretrained as a language model, or one that predicts audio tokens one at a time, they reach that
range at some tokens: the common prefix of every prompt, a closing 「。」, a tag. The largest of those inputs over a
family's own requests, on the CPU (2026-11-29):

| Transformer | Largest input of an FFN down projection |
|---|---|
| Qwen3-TTS 0.6B's code predictor (Q8_0) | 188,823 |
| Drama-3-Japanese's experts (StudioYebisu's Q4_K, a fine-tune of fishaudio/drama-3) | 86,682 |
| its shared expert | 66,927 |
| Drama-3's experts (Q4_K) | 19,103 |
| Qwen3-ASR 1.7B's decoder (Q8_0) | 14,904 |
| Drama-3's audio decoder | 9,543 |
| Haru-4B (F16) | 3,894 |
| Qwen3-TTS 0.6B's talker | 1,404 |
| Irodori-TTS v4.1's text encoder (F16) | 585 |
| the audio encoders, codecs, DiTs and flow heads of every family | below 240 |

Every other product's inputs stayed below 1,000, but for RE-USE's Mamba projections, which reach 7.07e4 and ask for
float already. Drama-3-Japanese's prompts gave logits that were not finite on Metal wherever an input passed 65504, and
only there: of fifteen requests, the seven whose largest input lay between 36,345 and 58,070 spoke and the eight above
65504 failed. Its distributor tells Vulkan users to turn fp16 off with environment variables. The official weights of the
same model stay at 19,103, so a fine-tune of a model that passes today can pass that range tomorrow.

## Decision

- **The FFN down projections of every transformer pretrained as a language model, or that predicts audio tokens one at
  a time, ask for their activations in float32's range**, through `mul_mat_f32_activations()` and
  `mul_mat_id_f32_activations()`: Qwen3.5's (Drama-3's experts and shared expert, Haru's layers), Qwen3's (Qwen3-TTS's
  talker and code predictor, Qwen3-ASR's decoder), Drama-3's audio decoder, Irodori-TTS's text encoders (ModernBERT and
  T5Gemma 2's, both pretrained as language models) and Nemotron 3.5 Transcribe's experts and shared expert. The rule
  goes by what a transformer is, not by what its weights measure, and a new family's port follows it.
- **The audio encoders, codecs, DiTs and flow heads do not ask**, whose FFN inputs stay two to three orders of magnitude
  below the range; nor does any other product of the language models, whose inputs a normalization or an attention
  bounds.
- **Any other product whose inputs reach that range asks too**, as RE-USE's Mamba projections do.
- **Every backend honors the request for every matrix type**, through the ggml fork, as the fork's record says: Metal
  scales the activations by a power of two into half precision's range and the products back, Vulkan keeps them on
  q8_1 or multiplies them in float, and the CPU multiplies an F16 matrix in float.

The alternatives were turned down:

- Asking only on the two products the issue reported. Every other language model's down projections would stay one
  fine-tune away from the same failure, as Qwen3-TTS's code predictor is one batched product away.
- Asking on every product of every graph. No product but the down projections and RE-USE's reaches a hundredth of the
  range, and each request costs Metal two small kernels before the product and Vulkan its cooperative matrices outside
  q8_1.
- Scaling a family's activations down before a product and back after it, in speech.cpp. The defect stays for every
  product the scale does not cover, and the CPU's result changes with it.
- Turning fp16 off on Vulkan (`GGML_VK_DISABLE_F16` and the cooperative matrix variables), as the distributor of
  Drama-3-Japanese advises. It changes the environment of the host's process and every product of every model.
- Choosing the products by measuring each model's weights. A fine-tune of measured weights passes the range unmeasured.

## Consequences

Products that ask keep their results on Metal bit for bit while their activations stay within 32768, which covers every
official model above: the audio of Drama-3 Q4_K, Qwen3-TTS 0.6B Q8_0 and Irodori-TTS v4.1 F16 and Q8_0 stayed the
same bit for bit (Apple M5, 2026-11-29); past it, they are scaled where they overflowed before. On Vulkan they move off
the cooperative matrix kernels to the scalar shaders where no q8_1 kernel takes their matrix, which on a GPU with
NVIDIA's cooperative matrix 2 is every quantized type, and its prompts slow, the more the longer they are: on an RTX
2080, Qwen3-ASR 1.7B Q8_0 recognized 12.8 s in 0.55 s against 0.49 s, Qwen3-TTS 0.6B Q8_0 gave its first audio in 31 ms
against 28 ms, and Irodori-TTS v4.1 F16's first audio stayed at 0.78 s (2026-11-29). In speech-bench on the same
machine against builds without the request (2026-11-30), Qwen3-ASR's RTFx in Q8_0 over 500 utterances of Common Voice
fell from 49 to 40 with the 0.6B model and from 25 to 21 with the 1.7B, and Qwen3-TTS's first audio of its three long
sentences came after 0.07 to 0.08 s against 0.04 s with the 0.6B model and after 0.10 to 0.11 s against 0.05 s with the
1.7B, its RTFx within 3%. A device's first run compiles the
new pipelines, which took Drama-3-Japanese's first audio there to 16.7 s once. On the CPU an F16 model's down
projections are computed in float, which changes their results by rounding.
