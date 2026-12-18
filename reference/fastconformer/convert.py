"""Converts a pinned NeMo FastConformer checkpoint with an RNN-T, TDT or CTC decoder to the one GGUF file the C++ port
reads.

usage: uv run python convert.py <model> <out dir>

Writes parakeet-tdt_ctc-0.6B-ja-F32.gguf, parakeet-tdt-0.6B-v3-F32.gguf, reazonspeech-nemo-619M-v2-F32.gguf,
Haas-616M-ja-v1.0-F32.gguf, Haas-629M-ja-v1.5-F32.gguf, nemotron-3.5-asr-streaming-0.6B-F32.gguf, KLab-ASR-<size>-v1.0-F32.gguf or the file of a
fine-tune of one of them, named under GGUF's naming convention, in layout 8: the frontend's window and mel filterbank,
the silence the model hears around its audio, the subsampling, the conformer layers, the prediction network, LSTM layers or Haas's Kimi Delta Attention layers, and
the joint, the vectors Haas-ja-v1.5 adds to the prediction network's input for each transcript mode but its default,
or a CTC checkpoint's head, with the SentencePiece pieces the token ids name and which of them stand for
bytes, the settings of the decoding transcribe() runs (greedy TDT's durations and limit, the beam and length of RNN-T's
alignment-length synchronous beam search, or greedy RNN-T's limit) and, for RNN-T's beam search, the limit of the greedy
decoding NeMo also runs on it, for Haas the settings of Haas-ASR's custom vocabulary with what SentencePiece encodes a
word with, for Haas-ja-v1.5 the speaker network that turns an enrollment into the voiceprint it follows, its SHA-256
and the FiLM of focus mode that follows the voiceprint, for a cache-aware streaming checkpoint the chunks it streams in
and its language prompt, for a model trained to stream as well (Haas-ja-v1.5) the window of Haas-ASR's buffered stream,
every other constant
the C++ reads and the model's identity in the GGUF specification's general keys. A hybrid checkpoint's CTC head is left
out, since NeMo decodes with its transducer.

Tensor shapes follow ggml, whose ne[0] is the last numpy axis: a Linear weight [out, in] is stored as is
(ne = [in, out]). Every tensor is written in float32; `speech quantize` makes the other weight types of the file, each
tensor in the type src/families/fastconformer/layout.cpp gives it. The batch norm of each convolution module is folded
into its depthwise convolution, which it follows in evaluation, and each LSTM layer's two biases are summed; the
convolution module of a streaming checkpoint and of KLab-ASR has a layer norm in place of the batch norm, which is
written as it is. A checkpoint whose conformer layers have no biases (ConformerEncoder's use_bias false) is written
without them, and fastconformer.encoder.use_bias says so. The speaker network's batch norms are folded into the
convolution or linear layer before or after them, but the one after each residual block's ReLU, which is written as
its scale and shift, and its feature maps' softmax weights are written as forward() computes them. Haas runs in the
environment of haas/ (pins.py).
"""

import argparse
import hashlib
import os
import re
import struct

import numpy as np
import torch
from gguf import GGUFValueType, GGUFWriter, LlamaFileType, naming_convention, size_label
from nemo.collections.asr.models import EncDecCTCModelBPE, EncDecHybridRNNTCTCBPEModel, EncDecRNNTBPEModel
from nemo.collections.asr.parts.preprocessing import features
from nemo.collections.asr.parts.submodules import multi_head_attention
from sentencepiece import sentencepiece_model_pb2

from pins import CHUNK_FRAMES, MODELS, STREAMING_MODELS, default_alpha_settings, restore

ARCH = "fastconformer"
# Each layout this converter has written, with the first release of speech.cpp whose reader takes it; it writes the
# last.
RELEASES = {1: "0.7.0", 2: "0.8.0", 3: "0.9.3", 4: "0.9.4", 5: "0.11.4", 6: "0.17.0", 7: "0.18.0", 8: "0.20.0"}
LAYOUT = max(RELEASES)
# The ISO 639 two-letter codes of the languages each checkpoint transcribes, from its model card, which requests give as
# BCP 47 tags. None of the offline checkpoints takes a language: parakeet-tdt-0.6b-v3 finds the language of the audio
# itself. A streaming checkpoint is told it by a prompt.
LANGUAGES = {
    "parakeet-tdt_ctc-0.6b-ja": ["ja"],
    "parakeet-tdt_ctc-0.6b-ja-dialogue": ["ja"],
    "reazonspeech-nemo-v2": ["ja"],
    "parakeet-tdt-0.6b-v3": ["en", "es", "fr", "de", "bg", "hr", "cs", "da", "nl", "et", "fi", "el", "hu", "it", "lv",
                             "lt", "mt", "pl", "pt", "ro", "sk", "sl", "sv", "ru", "uk"],
    "Haas-ja-v1.0": ["ja"],
    "Haas-ja-v1.0-dialogue": ["ja"],
    "Haas-ja-v1.5": ["ja"],
    # The languages of the 19 locales the card calls transcription-ready and the 13 it calls broad-coverage, which it
    # says transcribe out of the box; its 8 adaptation-ready locales need fine-tuning first.
    "nemotron-3.5-asr-streaming-0.6b": ["en", "es", "fr", "it", "pt", "nl", "de", "tr", "ru", "ar", "hi", "ja", "ko", "vi",
                                        "uk", "pl", "sv", "cs", "nb", "da", "bg", "fi", "hr", "sk", "zh", "hu", "ro", "et"],
    # DeNA's fine-tune was trained on Japanese, and its card evaluates nothing else.
    "nemotron-3.5-asr-streaming-0.6b-ja-dialogue": ["ja"],
    "KLab-ASR-v1.0": ["ja"],
}
# The locales of each streaming checkpoint's prompts that its languages take, in the order of NVIDIA's model card, whose
# first for a language is the one a request that names the language alone takes.
LOCALES = {
    "nemotron-3.5-asr-streaming-0.6b": [
        "en-US", "en-GB", "es-US", "es-ES", "fr-FR", "fr-CA", "it-IT", "pt-BR", "pt-PT", "nl-NL", "de-DE", "tr-TR", "ru-RU",
        "ar-AR", "hi-IN", "ja-JP", "ko-KR", "vi-VN", "uk-UA", "pl-PL", "sv-SE", "cs-CZ", "nb-NO", "da-DK", "bg-BG", "fi-FI",
        "hr-HR", "sk-SK", "zh-CN", "hu-HU", "ro-RO", "et-EE"],
    "nemotron-3.5-asr-streaming-0.6b-ja-dialogue": ["ja-JP"],
}
# The prompt a request without a language takes: auto, which has the model find the language, for NVIDIA's model, and
# ja-JP, which DeNA's card runs its fine-tune with.
DEFAULT_PROMPTS = {"nemotron-3.5-asr-streaming-0.6b": "auto", "nemotron-3.5-asr-streaming-0.6b-ja-dialogue": "ja-JP"}
# The chunk in encoder frames each streaming checkpoint's card streams in in its command: att_context_size [56, 13],
# 1120 ms, in NVIDIA's, and [56, 6], 560 ms, in DeNA's.
DEFAULT_CHUNK_FRAMES = {"nemotron-3.5-asr-streaming-0.6b": 14, "nemotron-3.5-asr-streaming-0.6b-ja-dialogue": 7}
# The SPDX identifier of each checkpoint's license, from its model card. OpenMDW-1.1 is not on the SPDX list, which has
# OpenMDW-1.0 (version 3.29.0), so it is a LicenseRef with the card's name and link in GGUF's general.license.name and
# general.license.link.
LICENSES = {"parakeet-tdt_ctc-0.6b-ja": "CC-BY-4.0", "parakeet-tdt_ctc-0.6b-ja-dialogue": "CC-BY-4.0",
            "parakeet-tdt-0.6b-v3": "CC-BY-4.0", "reazonspeech-nemo-v2": "Apache-2.0", "Haas-ja-v1.0": "Apache-2.0",
            "Haas-ja-v1.0-dialogue": "Apache-2.0", "Haas-ja-v1.5": "Apache-2.0", "nemotron-3.5-asr-streaming-0.6b": "LicenseRef-OpenMDW-1.1",
            "nemotron-3.5-asr-streaming-0.6b-ja-dialogue": "LicenseRef-OpenMDW-1.1", "KLab-ASR-v1.0": "CC-BY-NC-4.0"}
LICENSE_REFS = {"LicenseRef-OpenMDW-1.1": ("OpenMDW-1.1", "https://openmdw.ai/license/1-1/")}
# The parts of each model's name under GGUF's naming convention (ggml's docs/gguf.md): its line, its size where the name
# gives one, what it was trained toward (ja, the language of parakeet-tdt_ctc-0.6b-ja) and its version. Where the name
# gives no size, the size label is counted from the parameters of the file's tensors.
NAMES = {
    "parakeet-tdt_ctc-0.6b-ja": {"basename": "parakeet-tdt_ctc", "size_label": "0.6B", "finetune": "ja", "version": None},
    "parakeet-tdt_ctc-0.6b-ja-dialogue": {"basename": "parakeet-tdt_ctc", "size_label": "0.6B", "finetune": "ja-dialogue",
                                          "version": None},
    "parakeet-tdt-0.6b-v3": {"basename": "parakeet-tdt", "size_label": "0.6B", "finetune": None, "version": "v3"},
    "reazonspeech-nemo-v2": {"basename": "reazonspeech-nemo", "size_label": None, "finetune": None, "version": "v2"},
    "Haas-ja-v1.0": {"basename": "Haas", "size_label": None, "finetune": "ja", "version": "v1.0"},
    "Haas-ja-v1.0-dialogue": {"basename": "Haas", "size_label": None, "finetune": "ja-dialogue", "version": "v1.0"},
    "Haas-ja-v1.5": {"basename": "Haas", "size_label": None, "finetune": "ja", "version": "v1.5"},
    "nemotron-3.5-asr-streaming-0.6b": {"basename": "nemotron-3.5-asr-streaming", "size_label": "0.6B", "finetune": None,
                                        "version": None},
    "nemotron-3.5-asr-streaming-0.6b-ja-dialogue": {"basename": "nemotron-3.5-asr-streaming", "size_label": "0.6B",
                                                    "finetune": "ja-dialogue", "version": None},
    "KLab-ASR-v1.0": {"basename": "KLab-ASR", "size_label": None, "finetune": None, "version": "v1.0"},
}
# speech.cpp's addition to NeMo's segments: the marks that end a segment wherever they stand, for a model whose
# languages are written without spaces. NeMo ends a segment at one of its separators only where a word ends, which
# text without spaces between its words never reaches.
UNSPACED_LANGUAGES = {"ja", "zh"}
UNSPACED_BREAKS = ["。", "？", "！", "?", "!"]
# A language tag as the decoding's set_strip_lang_tags() matches it by default, without the spaces before it.
LANGUAGE_TAG = re.compile(r"<[a-z]{2}-[A-Z]{2}>")
# What fastconformer.frontend.normalize names each of FilterbankFeatures' normalizations: NeMo normalizes nothing for "NA".
NORMALIZATIONS = {"per_feature": "per_feature", "NA": "none"}


class Writer(GGUFWriter):
    """A GGUFWriter that writes an empty array of a given element type, which GGUFWriter refuses."""

    def _pack_val(self, val, vtype, add_vtype, sub_type=None):
        if vtype == GGUFValueType.ARRAY and sub_type is not None and len(val) == 0:
            return (self._pack("I", vtype) if add_vtype else b"") + self._pack("I", sub_type) + self._pack("Q", 0)
        return super()._pack_val(val, vtype, add_vtype, sub_type)


parser = argparse.ArgumentParser()
parser.add_argument("model", choices=sorted(MODELS | STREAMING_MODELS))
parser.add_argument("out_dir")
args = parser.parse_args()
os.makedirs(args.out_dir, exist_ok=True)

streaming = args.model in STREAMING_MODELS
pin = (STREAMING_MODELS if streaming else MODELS)[args.model]
model = restore(pin)
# A checkpoint with a CTC head alone, which transcribe() decodes with it; a hybrid's CTC head is left out.
ctc = isinstance(model, EncDecCTCModelBPE)
cfg = model.cfg
enc = cfg.encoder
featurizer = model.preprocessor.featurizer
encoder = model.encoder
# A streaming checkpoint's subsampling pads its convolutions causally, kernel - 1 before and stride - 1 after on both
# axes (CausalConv2D), where the others pad 1 on either side.
assert enc.subsampling == "dw_striding" and bool(enc.get("causal_downsampling", False)) == streaming
attention = encoder.self_attention_model
context = list(encoder.att_context_size)
if streaming:
    # A causal convolution module: its depthwise convolution sees the frames before its own alone, and a layer norm
    # follows it in place of the batch norm.
    assert enc.conv_norm_type == "layer_norm" and encoder.conv_context_size == [enc.conv_kernel_size - 1, 0]
    # Chunked attention (att_context_style chunked_limited): a chunk's frames attend to each other and to the left
    # context before the chunk, which the stream keeps in each layer's cache. Every chunk the card lists divides the
    # left context, so that the cache holds whole chunks and the stream's attention masks nothing but the frames before
    # the audio.
    assert attention == "rel_pos" and encoder.att_context_style == "chunked_limited"
    left_context = context[0]
    chunk_frames = CHUNK_FRAMES[args.model]
    assert all(c[0] == left_context for c in encoder.att_context_size_all)
    assert {r + 1 for _, r in encoder.att_context_size_all} <= {1, 2, 4, 7, 14} and set(chunk_frames) <= {1, 2, 4, 7, 14}
    assert all(left_context % n == 0 for n in chunk_frames) and DEFAULT_CHUNK_FRAMES[args.model] in chunk_frames
    # The subsampling's input frames per output frame at the first chunk and after, the input frames each chunk after
    # the first repeats from before it (pre_encode_cache_size), and the output frames it then drops, which those
    # repeated frames give (drop_extra_pre_encoded); none of them depends on the chunk.
    streaming_cfg = encoder.streaming_cfg
    assert encoder.pre_encode.get_sampling_frames() == [1, enc.subsampling_factor]
    assert streaming_cfg.pre_encode_cache_size[0] == 0 and streaming_cfg.cache_drop_size == 0
    assert streaming_cfg.last_channel_cache_size == left_context
    pre_encode_frames = int(streaming_cfg.pre_encode_cache_size[1])
    drop_frames = int(streaming_cfg.drop_extra_pre_encoded)
else:
    # A symmetric convolution module, with a batch norm or, in KLab-ASR, a layer norm after its depthwise convolution.
    assert enc.conv_norm_type in ("batch_norm", "layer_norm")
    assert encoder.conv_context_size == [(enc.conv_kernel_size - 1) // 2] * 2
    # Attention over the whole utterance, or Longformer's local attention with as many frames on either side and one or
    # more global tokens from the first frame on, whose queries, keys and values are the layer's own.
    assert encoder.att_context_style == "regular" and len(encoder.att_context_size_all) == 1
    if attention == "rel_pos":
        assert context == [-1, -1]
    else:
        assert attention == "rel_pos_local_attn" and context[0] == context[1] > 0, (attention, context)
        assert encoder.global_tokens == 1 or (encoder.global_tokens > 1 and encoder.global_tokens_spacing == 1)
        assert not encoder.global_attn_separate
assert featurizer.exact_pad is False and featurizer.frame_splicing == 1 and featurizer.mag_power == 2.0
# A streaming checkpoint's features are not normalized, since a chunk cannot see the utterance's statistics.
assert featurizer.normalize == ("NA" if streaming else "per_feature")
assert featurizer.log and featurizer.log_zero_guard_type == "add"
assert featurizer.pad_value == 0
# NeMo pads the features of a streaming checkpoint to no multiple of frames, which its buffer would hear as frames of
# the audio.
assert not streaming or featurizer.pad_to == 0
dec, decoding = model.decoder, model.decoding
prompted = streaming
if ctc:
    # ConvASRDecoder: a convolution of width 1 to the tokens and the blank, the last class, whose log-softmax NeMo
    # returns and the C++ leaves out, as it changes no argmax. transcribe() decodes it with greedy_batch,
    # GreedyBatchedCTCInfer, which takes each frame's argmax; NeMo's other CTC decodings are beam searches over a
    # language model.
    assert type(model) is EncDecCTCModelBPE and type(dec).__name__ == "ConvASRDecoder"
    assert len(dec.decoder_layers) == 1 and isinstance(dec.decoder_layers[0], torch.nn.Conv1d)
    head = dec.decoder_layers[0]
    assert head.kernel_size == (1,) and head.bias is not None and head.in_channels == enc.d_model
    assert head.out_channels == decoding.blank_id + 1 and dec.temperature == 1.0 and not dec.is_adapter_available()
    assert decoding.cfg.strategy == "greedy_batch" and type(decoding.decoding).__name__ == "GreedyBatchedCTCInfer"
    decoder, durations = "ctc", []
else:
    # The decoding the C++ ports for each kind of transducer: the one transcribe() runs by default, TDT's greedy label
    # looping (greedy_batch, GreedyBatchedTDTInfer) or RNN-T's alignment-length synchronous beam search (alsd,
    # BeamRNNTInfer), or for a streaming checkpoint RNN-T's greedy label looping (greedy_batch, GreedyBatchedRNNTInfer),
    # which NeMo's cache-aware streaming script runs. All feed the blank first as the prediction network's padding (its
    # embedding zero, so the blank is the start of the sequence) and use a ReLU joint. The joint's log-softmax, which
    # NeMo applies on the CPU alone, is left out; the beam search takes its own log-softmax over the tokens and the
    # blank, which the C++ computes. A streaming checkpoint is told its language by prompt_kernel
    # (EncDecRNNTBPEModelWithPrompt); a hybrid's CTC head is left aside while cur_decoder is "rnnt".
    dec, joint, decoding = model.decoder, model.joint, model.decoding
    if streaming:
        # NeMo 2.7.3, which Haas's environment pins, has no prompted model, so it is imported for a streaming checkpoint
        # alone.
        from nemo.collections.asr.models.rnnt_bpe_models_prompt import EncDecRNNTBPEModelWithPrompt
        from nemo.collections.asr.parts.submodules.rnnt_decoding import RNNTDecodingConfig
        from omegaconf import OmegaConf

        assert type(model) is EncDecRNNTBPEModelWithPrompt and model.concat
    else:
        # Haas-ja-v1.5 is Haas-ASR's UnifiedTransducerModel, an EncDecRNNTBPEModel with transcript modes, whose
        # transcribe() without a voiceprint and outside a stream runs the plain encoder and decoder.
        assert type(model) in (EncDecRNNTBPEModel, EncDecHybridRNNTCTCBPEModel) or type(model).__name__ == "UnifiedTransducerModel"
        assert isinstance(model, EncDecRNNTBPEModel) or model.cur_decoder == "rnnt"
    if streaming:
        # The streaming script's decoding: RNNTDecodingConfig's defaults with fused_batch_size -1.
        model.change_decoding_strategy(OmegaConf.structured(RNNTDecodingConfig(fused_batch_size=-1)), verbose=False)
        decoding = model.decoding
    decoder = {"GreedyBatchedTDTInfer": "tdt", "BeamRNNTInfer": "rnnt", "GreedyBatchedRNNTInfer": "rnnt_greedy"}[type(decoding.decoding).__name__]
    assert (decoder == "rnnt_greedy") == streaming
    if decoder == "tdt":
        assert decoding.cfg.strategy == "greedy_batch" and not decoding.cfg.get("big_blank_durations")
        assert type(decoding.decoding.decoding_computer).__name__ == "GreedyBatchedTDTLabelLoopingComputer"
        assert not decoding.decoding.decoding_computer.has_fusion_models()
        durations = [int(d) for d in decoding.cfg.durations]
    elif decoder == "rnnt_greedy":
        greedy = decoding.decoding
        assert decoding.cfg.strategy == "greedy_batch" and greedy.loop_labels
        assert type(greedy.decoding_computer).__name__ == "GreedyBatchedRNNTLabelLoopingComputer"
        assert not greedy.decoding_computer.has_fusion_models()
        greedy_max_symbols = greedy.max_symbols
        assert isinstance(greedy_max_symbols, int) and greedy_max_symbols > 0, greedy_max_symbols
        durations = []
    else:
        beam = decoding.decoding
        # A beam of 1 runs greedy_search() instead. The blank is the last class (index_incr 0), and a float target
        # length is a multiple of the frames.
        assert decoding.cfg.strategy == "alsd" and beam.search_algorithm == beam.align_length_sync_decoding
        assert beam.beam_size > 1 and beam.return_best_hypothesis and beam.softmax_temperature == 1.0
        assert beam.language_model is None and beam.ngram_lm is None and not beam.hat_subtract_ilm
        assert beam.blank == beam.vocab_size and isinstance(beam.alsd_max_target_length, float)
        # The greedy decoding a caller may choose instead, GreedyBatchedRNNTInfer or GreedyRNNTInfer, takes the most
        # tokens on one frame as RNNTDecoding reads it from the configuration's greedy settings; without a limit it
        # would emit tokens on one frame for as long as the joint gives them.
        greedy_max_symbols = decoding.cfg.greedy.get("max_symbols", None) or decoding.cfg.greedy.get("max_symbols_per_step", None)
        assert isinstance(greedy_max_symbols, int) and greedy_max_symbols > 0, greedy_max_symbols
        durations = []
    assert dec.blank_as_pad and dec.blank_idx == decoding.blank_id and not dec.random_state_sampling
    prediction = {"LSTMDropout": "lstm", "KDAPredictionNetwork": "kda"}[type(dec.prediction.dec_rnn).__name__]
    network = dec.prediction.dec_rnn
    if prediction == "lstm":
        # LSTMDropout is the plain LSTM rnn() makes without a normalization; its dropout is off in evaluation.
        assert network.lstm.proj_size == 0 and network.lstm.bias and not network.lstm.bidirectional
    else:
        # Haas's KDATransducerDecoder: pre-norm residual blocks of KimiDeltaAttention with nn.LayerNorm, the blank as the
        # embedding's padding and no normalization of its own, whose layers restore() makes Haas-ASR's TorchKDALayer, its
        # PyTorch layer of fla's KimiDeltaAttention with the same weights, which refuses safe_gate itself and whose short
        # convolutions always apply a SiLU. Each layer as the C++ computes it: short convolutions of q, k and v with a SiLU
        # and no bias, a gate without a lower bound and beta through a sigmoid in the kernel, as many value heads as heads,
        # values as wide as keys, and an output norm gated by a sigmoid.
        assert type(dec).__name__ == "KDATransducerDecoder" and cfg.decoder.get("normalization_mode") is None
        assert len(network.layers) == len(network.norms) == dec.pred_rnn_layers
        first = network.layers[0]
        for layer, norm in zip(network.layers, network.norms):
            assert type(layer).__name__ == "TorchKDALayer" and layer.use_short_conv and not layer.conv_bias
            assert not layer.allow_neg_eigval and layer.lower_bound is None
            assert layer.num_v_heads == layer.num_heads and layer.head_v_dim == layer.head_k_dim
            assert layer.f_proj[0].out_features == layer.g_proj[0].out_features == layer.head_v_dim
            assert layer.f_proj[0].bias is None and layer.f_proj[1].bias is None and layer.g_proj[0].bias is None
            assert layer.g_proj[1].bias is not None and layer.b_proj.bias is None and layer.o_proj.bias is None
            assert all(c.bias is None for c in (layer.q_conv1d, layer.k_conv1d, layer.v_conv1d))
            assert layer.o_norm.activation == "sigmoid" and layer.o_norm.weight is not None and layer.o_norm.bias is None
            assert (layer.num_heads, layer.head_k_dim, layer.conv_size, layer.o_norm.eps) == (
                first.num_heads, first.head_k_dim, first.conv_size, first.o_norm.eps)
            assert type(norm) is torch.nn.LayerNorm and norm.elementwise_affine and norm.eps == network.norms[0].eps
        assert network.final_norm is None or (type(network.final_norm) is torch.nn.LayerNorm and network.final_norm.eps == network.norms[0].eps)
    assert not dec.is_adapter_available() and not joint.is_adapter_available()
    assert float(dec.prediction.embed.weight[dec.blank_idx].abs().max()) == 0
    assert joint.activation == "relu" and joint.temperature == 1.0
    assert joint.num_extra_outputs == len(durations) == len(decoding.durations or [])
    assert joint.joint_net[-1].out_features == decoding.blank_id + 1 + len(durations)

w = Writer(None, ARCH)


def add_array(key, values, element):
    """An array with its element type given, not inferred from its first value."""
    w.add_key_value(key, list(values), GGUFValueType.ARRAY, sub_type=element)


w.add_uint32("speech.layout", LAYOUT)
w.add_string("speech.requires", RELEASES[LAYOUT])
w.add_string("speech.task", "recognition")
w.add_uint32("speech.sample_rate", int(featurizer.sample_rate))
# The silence on either side of the audio that the checkpoint's own package adds before transcribe() hears it (pins.py).
w.add_uint32("fastconformer.audio.edge_silence_samples", round(pin.get("edge_silence_seconds", 0) * int(featurizer.sample_rate)))
w.add_string("speech.language_use", "steers" if prompted else "checked")

# The frontend: FilterbankFeatures' parameters, its normalization, and the guard of the normalization per mel bin,
# CONSTANT in features.py, which no other normalization takes.
w.add_uint32("fastconformer.frontend.n_fft", int(featurizer.n_fft))
w.add_uint32("fastconformer.frontend.hop_length", int(featurizer.hop_length))
w.add_uint32("fastconformer.frontend.n_mels", int(featurizer.nfilt))
w.add_float32("fastconformer.frontend.preemphasis", float(featurizer.preemph))
w.add_float32("fastconformer.frontend.log_guard", float(featurizer.log_zero_guard_value))
w.add_string("fastconformer.frontend.normalize", NORMALIZATIONS[featurizer.normalize])
if featurizer.normalize == "per_feature":
    w.add_float32("fastconformer.frontend.std_guard", float(features.CONSTANT))

# The encoder. pos_base is INF_VAL of multi_head_attention.py, the base of RelPositionalEncoding's
# wavelengths; ff_factor is ConformerLayer's fc_factor, the weight of each half-step feed-forward.
w.add_uint32("fastconformer.encoder.d_model", int(enc.d_model))
w.add_uint32("fastconformer.encoder.num_layers", int(enc.n_layers))
w.add_uint32("fastconformer.encoder.num_heads", int(enc.n_heads))
w.add_uint32("fastconformer.encoder.conv_kernel", int(enc.conv_kernel_size))
w.add_uint32("fastconformer.encoder.subsampling_factor", int(enc.subsampling_factor))
w.add_float32("fastconformer.encoder.norm_eps", float(model.encoder.layers[0].norm_out.eps))
w.add_float32("fastconformer.encoder.pos_base", float(multi_head_attention.INF_VAL))
w.add_float32("fastconformer.encoder.xscale", float(model.encoder.xscale or 1.0))
w.add_float32("fastconformer.encoder.ff_factor", float(model.encoder.layers[0].fc_factor))
# Whether the linear layers of the feed-forward modules and the attention and the pointwise convolutions have biases;
# with a batch norm, the depthwise convolution has one either way once the batch norm is folded into it.
use_bias = bool(model.encoder.layers[0].feed_forward1.use_bias)
assert all(bool(m.use_bias) == use_bias for layer in model.encoder.layers
           for m in (layer.feed_forward1, layer.feed_forward2, layer.self_attn, layer.conv))
w.add_bool("fastconformer.encoder.use_bias", use_bias)
w.add_string("fastconformer.encoder.attention", "rel_pos_chunked" if streaming else attention)
if attention == "rel_pos_local_attn":
    w.add_uint32("fastconformer.encoder.attention_context", int(context[0]))
    w.add_uint32("fastconformer.encoder.global_tokens", int(encoder.global_tokens))
elif streaming:
    w.add_uint32("fastconformer.encoder.attention_context", int(left_context))
w.add_bool("fastconformer.encoder.causal_subsampling", streaming)
# The frames before and after its own that the depthwise convolution sees, which sum to its kernel less one, and the
# norm after it: a batch norm, which the converter folds into the convolution, or a layer norm.
add_array("fastconformer.encoder.conv_context", [int(n) for n in encoder.conv_context_size], GGUFValueType.INT32)
w.add_string("fastconformer.encoder.conv_norm", enc.conv_norm_type)
if streaming:
    add_array("fastconformer.streaming.chunk_frames", chunk_frames, GGUFValueType.INT32)
    w.add_uint32("fastconformer.streaming.default_chunk_frames", DEFAULT_CHUNK_FRAMES[args.model])
    w.add_uint32("fastconformer.streaming.pre_encode_frames", pre_encode_frames)
    w.add_uint32("fastconformer.streaming.drop_frames", drop_frames)
# The window of a model trained both offline and streaming, which Haas-ASR streams by NeMo's buffered algorithm
# (haas_asr/streaming.py), in encoder frames: the config's `unified` left context and default chunk and right context,
# the chunks a stream takes, those of Haas-ASR's CHUNKS within the range of the chunks the model was trained on, and the
# right contexts it was trained on, any between whose least and most a stream takes, as streaming.window() allows them.
# Its encoder is the offline one, its attention over the whole utterance and its convolutions symmetric, which the
# window restricts. Every other checkpoint has no chunks and none of the rest.
unified = cfg.get("unified")
unified_chunks = []
if unified is not None:
    from haas_asr import streaming as haas_streaming

    assert not streaming and attention == "rel_pos" and not pin.get("edge_silence_seconds")
    assert unified.get("chunks") and unified.get("rights")
    trained = [int(c) for c in unified.chunks]
    unified_chunks = [c for c in haas_streaming.CHUNKS if min(trained) <= c <= max(trained)]
    rights = [int(r) for r in unified.rights]
    assert int(unified.chunk) in unified_chunks and min(rights) <= int(unified.right) <= max(rights) and int(unified.left) >= 0
    assert haas_streaming.window(model) == haas_streaming.StreamingContext(int(unified.left), int(unified.chunk), int(unified.right))
add_array("fastconformer.unified.chunks", unified_chunks, GGUFValueType.INT32)
if unified_chunks:
    w.add_uint32("fastconformer.unified.left", int(unified.left))
    w.add_uint32("fastconformer.unified.chunk", int(unified.chunk))
    w.add_uint32("fastconformer.unified.right", int(unified.right))
    add_array("fastconformer.unified.rights", rights, GGUFValueType.INT32)
# The language prompt: the locales of the file's languages, each with the index of the one-hot input it gives, the
# index that has the model find the language itself, and the prompt a request without a language takes.
locales = LOCALES.get(args.model, [])
add_array("fastconformer.prompt.locales", locales, GGUFValueType.STRING)
if prompted:
    prompts = {str(name): int(index) for name, index in cfg.model_defaults.prompt_dictionary.items()}
    assert all(locale in prompts and locale.split("-")[0] in LANGUAGES[args.model] for locale in locales)
    assert {locale.split("-")[0] for locale in locales} == set(LANGUAGES[args.model])
    assert all(0 <= index < model.num_prompts for index in prompts.values())
    add_array("fastconformer.prompt.ids", [prompts[locale] for locale in locales], GGUFValueType.INT32)
    w.add_uint32("fastconformer.prompt.auto_id", prompts["auto"])
    w.add_string("fastconformer.prompt.default", DEFAULT_PROMPTS[args.model])
    assert DEFAULT_PROMPTS[args.model] == "auto" or DEFAULT_PROMPTS[args.model] in locales

# The joint's classes are the tokenizer's ids, a blank after them, then one per duration.
tokenizer = model.tokenizer
assert not tokenizer.legacy
proto = sentencepiece_model_pb2.ModelProto()
proto.ParseFromString(tokenizer.tokenizer.serialized_model_proto())
# Normal, user-defined, unknown and byte pieces only: SentencePiece writes a user-defined piece (parakeet-tdt-0.6b-v3's
# <|en|> and the other tags) as it writes a normal one, and the C++ detokenizer handles no control pieces. A tokenizer
# with byte fallback (Haas's) has a byte piece <0xXX> for each of the 256 bytes.
allowed = (proto.SentencePiece.NORMAL, proto.SentencePiece.USER_DEFINED, proto.SentencePiece.UNKNOWN, proto.SentencePiece.BYTE)
assert all(p.type in allowed for p in proto.pieces)
byte_pieces = {int(p.piece[3:5], 16): i for i, p in enumerate(proto.pieces) if p.type == proto.SentencePiece.BYTE}
assert all(proto.pieces[i].piece == f"<0x{b:02X}>" for b, i in byte_pieces.items())
assert sorted(byte_pieces) == (list(range(256)) if proto.trainer_spec.byte_fallback else [])
assert not proto.trainer_spec.treat_whitespace_as_suffix
blank = int(decoding.blank_id)
assert blank == len(proto.pieces) == tokenizer.vocab_size
w.add_string("fastconformer.decoder.kind", decoder)
w.add_uint32("fastconformer.decoder.blank_id", blank)
if not ctc:
    w.add_uint32("fastconformer.decoder.prediction_layers", int(dec.pred_rnn_layers))
    w.add_string("fastconformer.decoder.prediction", prediction)
if not ctc and prediction == "kda":
    w.add_uint32("fastconformer.decoder.kda.num_heads", int(first.num_heads))
    # The epsilon of the blocks' layer norms and of the final one, and of the output norm of each KDA layer.
    w.add_float32("fastconformer.decoder.kda.norm_eps", float(network.norms[0].eps))
    w.add_float32("fastconformer.decoder.kda.gate_norm_eps", float(first.o_norm.eps))
    # The epsilon under the square root of the normalization of q and k: QK_L2NORM_EPS of TorchKDALayer, a literal of
    # fla's fused_recurrent_kda_fwd_kernel (fla/ops/kda/fused_recurrent.py): b_q / tl.sqrt(tl.sum(b_q * b_q) + 1e-6).
    from haas_asr import _kda_torch

    w.add_float32("fastconformer.decoder.kda.qk_norm_eps", float(_kda_torch.QK_L2NORM_EPS))
    w.add_bool("fastconformer.decoder.kda.final_norm", network.final_norm is not None)
# The transcript modes, the default first, whose vector is zero: Haas-ASR's ModeTransducerModel adds the learned
# vector of each other mode to the prediction network's input at every step of the decoding, the blank it starts with
# included (haas_asr.modes). Every other checkpoint has none.
modes = [] if ctc else list(getattr(model, "modes", []))
assert not modes or (modes[0] == model.default_mode and modes[1:] == model.mode_tag_names and len(set(modes)) == len(modes) > 1)
if modes:
    assert tuple(model.mode_tags.prednet_term.shape) == (len(modes) - 1, dec.pred_hidden)
add_array("fastconformer.decoder.modes", modes, GGUFValueType.STRING)
if decoder == "tdt":
    add_array("fastconformer.decoder.tdt.durations", durations, GGUFValueType.INT32)
    # The most tokens emitted on one frame before the decoding moves to the next.
    w.add_uint32("fastconformer.decoder.tdt.max_symbols", int(decoding.decoding.max_symbols))
elif decoder == "rnnt_greedy":
    w.add_uint32("fastconformer.decoder.rnnt.max_symbols", greedy_max_symbols)
elif decoder == "rnnt":
    w.add_uint32("fastconformer.decoder.rnnt.beam_size", int(beam.beam_size))
    # Whether the best of the finished hypotheses is the one with the highest score per label, the blank it starts
    # with counted.
    w.add_bool("fastconformer.decoder.rnnt.score_norm", bool(beam.score_norm))
    # The most labels a hypothesis takes, as a multiple of the encoder's frames.
    w.add_float32("fastconformer.decoder.rnnt.max_target_ratio", float(beam.alsd_max_target_length))
    # The most tokens greedy decoding emits on one frame before it moves to the next.
    w.add_uint32("fastconformer.decoder.rnnt.max_symbols", greedy_max_symbols)
# The marks that end a segment where a word ends: the checkpoint's decoding segment_seperators, or NeMo's default
# (".", "?", "!") when it sets none, as the decoding object takes them.
add_array("fastconformer.segment.separators", list(decoding.segment_seperators), GGUFValueType.STRING)
unspaced = all(language in UNSPACED_LANGUAGES for language in LANGUAGES[args.model])
add_array("fastconformer.segment.breaks", UNSPACED_BREAKS if unspaced else [], GGUFValueType.STRING)
add_array("fastconformer.tokenizer.tokens", [p.piece for p in proto.pieces], GGUFValueType.STRING)
add_array("fastconformer.tokenizer.byte_pieces", [byte_pieces[b] for b in sorted(byte_pieces)], GGUFValueType.INT32)
w.add_uint32("fastconformer.tokenizer.unknown_id", int(tokenizer.tokenizer.unk_id()))
w.add_string("fastconformer.tokenizer.unknown_surface", proto.trainer_spec.unk_surface)
# Whether SentencePiece's decoder drops the leading "▁" of each piece until the text is no longer empty, which it
# does when either normalizer option is set.
w.add_bool("fastconformer.tokenizer.strip_leading_space",
           bool(proto.normalizer_spec.add_dummy_prefix or proto.normalizer_spec.remove_extra_whitespaces))
# The marks before which the decoding removes one whitespace character. The C++ looks for a space only,
# the one whitespace character a decoded text can hold when no piece holds another and the unknown surface
# holds only spaces.
assert not any(c.isspace() for p in proto.pieces for c in p.piece)
assert all(c == " " or not c.isspace() for c in proto.trainer_spec.unk_surface)
add_array("fastconformer.tokenizer.punctuation", sorted(decoding.supported_punctuation or []), GGUFValueType.STRING)
# The custom vocabulary of Haas-ASR (haas_asr.vocabulary and haas_asr.boosting), which its package offers for its
# model alone: each word's spellings are encoded by the tokenizer and boosted while decoding by NeMo's boosting tree.
vocabulary = "haas-asr" if pin.get("environment") == "haas" else "none"
w.add_string("fastconformer.vocabulary.kind", vocabulary)
if vocabulary == "haas-asr":
    from haas_asr import boosting
    from nemo.collections.asr.parts.context_biasing.boosting_graph_batched import BoostingTreeModelConfig

    # SentencePiece's encoding of a BPE model: the pieces' scores rank the merges, after the normalizer's precompiled
    # character map and its options have normalized the text.
    assert proto.trainer_spec.model_type == proto.trainer_spec.BPE
    # The C++ encoder takes normal, unknown and byte pieces alone, which the tokens, the unknown id and the byte pieces
    # say: SentencePiece treats a user-defined, control or unused piece otherwise in its encoding.
    assert all(p.type in (proto.SentencePiece.NORMAL, proto.SentencePiece.UNKNOWN, proto.SentencePiece.BYTE) for p in proto.pieces)
    add_array("fastconformer.tokenizer.scores", [float(p.score) for p in proto.pieces], GGUFValueType.FLOAT32)
    add_array("fastconformer.tokenizer.charsmap", list(proto.normalizer_spec.precompiled_charsmap), GGUFValueType.UINT8)
    w.add_bool("fastconformer.tokenizer.add_dummy_prefix", bool(proto.normalizer_spec.add_dummy_prefix))
    w.add_bool("fastconformer.tokenizer.remove_extra_whitespaces", bool(proto.normalizer_spec.remove_extra_whitespaces))
    w.add_bool("fastconformer.tokenizer.escape_whitespaces", bool(proto.normalizer_spec.escape_whitespaces))
    # The tree haas_asr compiles: ContextGraph's bonus per token and its depth scaling (boosting.CONTEXT_SCORE and
    # DEPTH_SCALING), and GPUBoostingTreeModel's score of a token that starts no word with BoostingTreeModelConfig's
    # defaults, whose uniform weights are off.
    defaults = BoostingTreeModelConfig()
    assert not defaults.uniform_weights
    w.add_float32("fastconformer.vocabulary.context_score", float(boosting.CONTEXT_SCORE))
    w.add_float32("fastconformer.vocabulary.depth_scaling", float(boosting.DEPTH_SCALING))
    w.add_float32("fastconformer.vocabulary.unk_score", float(defaults.unk_score))
    # Vocabulary's boosting strength when none is given, default_alpha() of the number of words.
    alpha = default_alpha_settings()
    w.add_float32("fastconformer.vocabulary.alpha", alpha["alpha"])
    w.add_uint32("fastconformer.vocabulary.alpha_words", alpha["alpha_words"])
    w.add_float32("fastconformer.vocabulary.least_alpha", alpha["least_alpha"])
    w.add_uint32("fastconformer.vocabulary.least_alpha_words", alpha["least_alpha_words"])
    w.add_uint32("fastconformer.vocabulary.alpha_decimals", alpha["alpha_decimals"])
    # has_speech(): audio of which no frame of speech_frame samples is speech_rms loud is not boosted.
    w.add_float32("fastconformer.vocabulary.speech_rms", float(boosting.SPEECH_RMS))
    w.add_uint32("fastconformer.vocabulary.speech_frame", int(boosting.SPEECH_FRAME))
# The pieces that are language tags, which a prompted model writes after the last mark of a sentence and which the C++
# removes from the text as strip_lang_tags does, with the spaces before them. The decoding strips none itself; NeMo
# before 3.0, in which Haas runs, has no such option and strips none.
assert not getattr(decoding, "strip_lang_tags", False)
tags = [i for i, p in enumerate(proto.pieces) if LANGUAGE_TAG.fullmatch(p.piece)] if prompted else []
assert not prompted or {proto.pieces[i].piece[1:-1] for i in tags} >= set(locales)
add_array("fastconformer.tokenizer.language_tags", tags, GGUFValueType.INT32)

sd = {k: v.detach().float().cpu().numpy() for k, v in model.state_dict().items()}


def add(name, data):
    w.add_tensor(name, np.ascontiguousarray(data, dtype=np.float32))


add("frontend.window", sd["preprocessor.featurizer.window"])
add("frontend.filterbank", sd["preprocessor.featurizer.fb"][0])

# The subsampling's nn.Sequential: Conv2d, ReLU, then (depthwise Conv2d, pointwise Conv2d, ReLU) per halving.
s = "encoder.pre_encode."
add("sub.conv.0.weight", sd[s + "conv.0.weight"])
add("sub.conv.0.bias", sd[s + "conv.0.bias"])
for i in range(1, int(np.log2(enc.subsampling_factor))):
    dw, pw = 3 * i - 1, 3 * i
    add(f"sub.conv.{i}.dw.weight", sd[s + f"conv.{dw}.weight"])
    add(f"sub.conv.{i}.dw.bias", sd[s + f"conv.{dw}.bias"])
    add(f"sub.conv.{i}.pw.weight", sd[s + f"conv.{pw}.weight"][:, :, 0, 0])
    add(f"sub.conv.{i}.pw.bias", sd[s + f"conv.{pw}.bias"])
add("sub.out.weight", sd[s + "out.weight"])
add("sub.out.bias", sd[s + "out.bias"])

d = int(enc.d_model)
for l in range(int(enc.n_layers)):
    a, o = f"encoder.layers.{l}.", f"blk.{l}."

    def linear(src, dst, bias=use_bias):
        add(dst + ".weight", sd[a + src + ".weight"])
        if bias:
            add(dst + ".bias", sd[a + src + ".bias"])

    def norm(src, dst):
        add(dst + ".weight", sd[a + src + ".weight"])
        add(dst + ".bias", sd[a + src + ".bias"])

    for ff in ("1", "2"):
        norm(f"norm_feed_forward{ff}", o + f"ff{ff}_norm")
        linear(f"feed_forward{ff}.linear1", o + f"ff{ff}_up")
        linear(f"feed_forward{ff}.linear2", o + f"ff{ff}_down")
    norm("norm_self_att", o + "attn_norm")
    for x in ("q", "k", "v", "out"):
        linear(f"self_attn.linear_{x}", o + f"attn_{x}")
    linear("self_attn.linear_pos", o + "attn_pos", bias=False)
    add(o + "attn_pos_bias_u", sd[a + "self_attn.pos_bias_u"])
    add(o + "attn_pos_bias_v", sd[a + "self_attn.pos_bias_v"])

    norm("norm_conv", o + "conv_norm")
    # GLU keeps the first half of the pointwise convolution's channels and gates them with the second.
    pw1 = sd[a + "conv.pointwise_conv1.weight"][:, :, 0]
    add(o + "conv_pw1_a.weight", pw1[:d])
    add(o + "conv_pw1_gate.weight", pw1[d:])
    if use_bias:
        add(o + "conv_pw1_a.bias", sd[a + "conv.pointwise_conv1.bias"][:d])
        add(o + "conv_pw1_gate.bias", sd[a + "conv.pointwise_conv1.bias"][d:])
    bn = a + "conv.batch_norm."
    if enc.conv_norm_type == "batch_norm":
        scale = sd[bn + "weight"] / np.sqrt(sd[bn + "running_var"] + model.encoder.layers[l].conv.batch_norm.eps)
        dw_bias = sd[a + "conv.depthwise_conv.bias"] if use_bias else 0
        add(o + "conv_dw.weight", sd[a + "conv.depthwise_conv.weight"][:, 0, :] * scale[:, None])
        add(o + "conv_dw.bias", (dw_bias - sd[bn + "running_mean"]) * scale + sd[bn + "bias"])
    else:
        # NeMo names the layer norm after the depthwise convolution batch_norm as well; its epsilon is the other norms'.
        assert model.encoder.layers[l].conv.batch_norm.eps == model.encoder.layers[0].norm_out.eps
        add(o + "conv_dw.weight", sd[a + "conv.depthwise_conv.weight"][:, 0, :])
        if use_bias:
            add(o + "conv_dw.bias", sd[a + "conv.depthwise_conv.bias"])
        norm("conv.batch_norm", o + "conv_dw_norm")
    add(o + "conv_pw2.weight", sd[a + "conv.pointwise_conv2.weight"][:, :, 0])
    if use_bias:
        add(o + "conv_pw2.bias", sd[a + "conv.pointwise_conv2.bias"])
    norm("norm_out", o + "out_norm")

if ctc:
    # The head's convolution of width 1, [outputs, d_model, 1], as the matrix of a linear layer.
    add("ctc.weight", sd["decoder.decoder_layers.0.weight"][:, :, 0])
    add("ctc.bias", sd["decoder.decoder_layers.0.bias"])
else:
    # The prediction network: an embedding of the tokens and the blank, then LSTM layers whose gates are stacked as
    # PyTorch stacks them, input, forget, cell and output, or KDA blocks. A short convolution's kernel [channels, 1,
    # taps] is written [channels, taps], the oldest input's tap first, as ggml_ssm_conv() takes it.
    add("pred.embed.weight", sd["decoder.prediction.embed.weight"])
    for l in range(int(dec.pred_rnn_layers)):
        if prediction == "lstm":
            r = "decoder.prediction.dec_rnn.lstm."
            add(f"pred.lstm.{l}.ih.weight", sd[r + f"weight_ih_l{l}"])
            add(f"pred.lstm.{l}.hh.weight", sd[r + f"weight_hh_l{l}"])
            add(f"pred.lstm.{l}.bias", sd[r + f"bias_ih_l{l}"] + sd[r + f"bias_hh_l{l}"])
            continue
        r, o = f"decoder.prediction.dec_rnn.layers.{l}.", f"pred.kda.{l}."
        add(o + "norm.weight", sd[f"decoder.prediction.dec_rnn.norms.{l}.weight"])
        add(o + "norm.bias", sd[f"decoder.prediction.dec_rnn.norms.{l}.bias"])
        for x in ("q", "k", "v"):
            add(o + f"{x}.weight", sd[r + f"{x}_proj.weight"])
            add(o + f"{x}_conv.weight", sd[r + f"{x}_conv1d.weight"][:, 0, :])
        add(o + "f_a.weight", sd[r + "f_proj.0.weight"])
        add(o + "f_b.weight", sd[r + "f_proj.1.weight"])
        add(o + "b.weight", sd[r + "b_proj.weight"])
        add(o + "a_log", sd[r + "A_log"])
        add(o + "dt_bias", sd[r + "dt_bias"])
        add(o + "g_a.weight", sd[r + "g_proj.0.weight"])
        add(o + "g_b.weight", sd[r + "g_proj.1.weight"])
        add(o + "g_b.bias", sd[r + "g_proj.1.bias"])
        add(o + "o_norm.weight", sd[r + "o_norm.weight"])
        add(o + "o.weight", sd[r + "o_proj.weight"])
    if prediction == "kda" and network.final_norm is not None:
        add("pred.norm.weight", sd["decoder.prediction.dec_rnn.final_norm.weight"])
        add("pred.norm.bias", sd["decoder.prediction.dec_rnn.final_norm.bias"])
    if prediction == "kda":
        # Every tensor of the KDA layers is written above.
        kda_parts = ["q_proj.weight", "k_proj.weight", "v_proj.weight", "q_conv1d.weight", "k_conv1d.weight", "v_conv1d.weight",
                     "f_proj.0.weight", "f_proj.1.weight", "b_proj.weight", "A_log", "dt_bias", "g_proj.0.weight", "g_proj.1.weight",
                     "g_proj.1.bias", "o_norm.weight", "o_proj.weight"]
        expected = {f"layers.{l}.{part}" for l in range(int(dec.pred_rnn_layers)) for part in kda_parts}
        expected |= {f"norms.{l}.{part}" for l in range(int(dec.pred_rnn_layers)) for part in ("weight", "bias")}
        expected |= {f"final_norm.{part}" for part in ("weight", "bias")} if network.final_norm is not None else set()
        present = {k[len("decoder.prediction.dec_rnn."):] for k in sd if k.startswith("decoder.prediction.dec_rnn.")}
        assert present == expected, sorted(present ^ expected)
    if modes:
        # [modes - 1, hidden], a row per mode after the default.
        add("pred.modes", sd["mode_tags.prednet_term"])
    for x in ("enc", "pred"):
        add(f"joint.{x}.weight", sd[f"joint.{x}.weight"])
        add(f"joint.{x}.bias", sd[f"joint.{x}.bias"])
    add("joint.out.weight", sd["joint.joint_net.2.weight"])
    add("joint.out.bias", sd["joint.joint_net.2.bias"])
if prompted:
    # prompt_kernel: a Linear over each encoder frame with the one-hot prompt after it, a ReLU and a Linear back to
    # d_model. The first Linear's columns for the prompts are written as rows, one per prompt, so that the one-hot
    # product is the row of the prompt.
    kernel = model.prompt_kernel
    assert len(kernel) == 3 and isinstance(kernel[1], torch.nn.ReLU)
    assert kernel[0].in_features == d + model.num_prompts and kernel[2].out_features == d
    up = sd["prompt_kernel.0.weight"]
    add("prompt.up.weight", up[:, :d])
    add("prompt.up.prompts", up[:, d:].T)
    add("prompt.up.bias", sd["prompt_kernel.0.bias"])
    add("prompt.down.weight", sd["prompt_kernel.2.weight"])
    add("prompt.down.bias", sd["prompt_kernel.2.bias"])

# The speaker network of a checkpoint with a speaker condition, Haas-ASR's SpeakerEmbedder (haas_asr/speaker.py), which
# turns an enrollment into the unit-length voiceprint focus mode follows: ReDimNet2 (haas_asr/_redimnet2) in evaluation
# with its TF front end, under spk., and its constants under fastconformer.speaker. Every other checkpoint has none.
speaker = getattr(model, "speaker_embedder", None) if getattr(model, "has_speaker_condition", False) else None
w.add_string("fastconformer.speaker.network", "none" if speaker is None else "redimnet2")
if speaker is not None:
    import inspect

    import haas_asr.speaker as haas_speaker
    from haas_asr._redimnet2.layers import attention as redim_attention
    from haas_asr._redimnet2.layers import blocks as redim_blocks
    from haas_asr._redimnet2.layers import convnext, features_tf, layernorm, poolings, redim_structural, resblocks

    net, prefix = speaker.net, "speaker_embedder.net."
    backbone = net.backbone
    taken = set()

    def take(name):
        taken.add(prefix + name)
        return sd[prefix + name]

    def folded(name, module):
        """A batch norm in evaluation as the scale and shift it applies, in float64."""
        taken.add(prefix + name + "num_batches_tracked")
        scale = take(name + "weight").astype(np.float64) / np.sqrt(take(name + "running_var").astype(np.float64) + module.eps)
        return scale, take(name + "bias") - take(name + "running_mean").astype(np.float64) * scale

    def mix(name):
        """weigth1d's weights over the feature maps it sums, the softmax of its parameter that forward() takes, [maps, C F]."""
        return torch.softmax(torch.from_numpy(take(name)), dim=1)[0, :, :, 0].numpy()

    def kernel_2d(name):
        """A depthwise kernel [C, 1, frequency, time] with its two axes swapped, so that ggml's width is the frequency."""
        return take(name).transpose(0, 1, 3, 2)

    # The variant the C++ ports: ReDimNet2Wrap with the TF mel front end, no subnet, causality, dual aggregation,
    # frequency encoding or SDWM/v2 time blocks, the time blocks of 4 ConvNeXt-like blocks and a transformer layer
    # ("conv+att"), the 2D blocks basic ResNet blocks without SE, a group norm after every feature map, the head over the
    # last feature map in two dimensions, and attentive statistics pooling with global context.
    assert type(net.spec) is features_tf.TFMelBanks and type(net.pool) is poolings.ASTP and net.pool.global_context_att
    assert net.pad_right_samples is None and net.before_pool_offset is None and net.bn2 is None
    assert not (backbone.causal or backbone.tcm_v2 or backbone.use_sdwm or backbone.is_subnet or backbone.dual_agg)
    assert backbone.block_1d_type == "conv+att" and backbone.block_2d_type == "basic_resnet"
    assert backbone.fm_weigthing_type == "NC" and backbone.agg_gnorm == backbone.C
    assert type(backbone.fin_to2d) is redim_structural.to2d and isinstance(backbone.head, torch.nn.Conv2d)
    assert backbone.head.kernel_size == (1, 1) and not hasattr(backbone, "stage0_pre")

    # The front end (TFMelBanks): the signal normalized to zero mean and unit standard deviation (NormalizeAudio),
    # pre-emphasized with the second sample reflected before the first (PreEmphasis), the power of a DFT of each
    # hop_length-th frame of 400 windowed samples, zero-padded to n_fft, with hop_length / 2 zeros before and after the
    # signal (SpectralFeaturesTF's conv1d), through the mel filterbank, the log, and each mel bin less its mean over the
    # frames. Its one eps guards the standard deviation, clips the power and the mel power to [eps, 1 / eps] and is
    # added before the log.
    normalize, emphasis, stft = net.spec.torchfbank
    assert type(normalize) is features_tf.NormalizeAudio and type(emphasis) is features_tf.PreEmphasis
    assert type(stft) is features_tf.SpectralFeaturesTF and type(net.spec.specaug) is torch.nn.Identity
    eps = float(net.spec.eps)
    assert normalize.eps == stft.eps == eps
    assert stft.features == "melbanks" and stft.fft_mode == "abs" and not stft.log_mels and not stft.sqrt_real_imag
    assert not stft.normalize_spectrogram and not stft.normalize_signal and not stft.return_img
    assert np.array_equal(take("spec.torchfbank.1.flipped_filter")[0, 0], np.array([-emphasis.coef, 1], dtype=np.float32))
    # The kernels of the DFT are its cosines and sines at the n_fft // 2 bins below Nyquist times the window, so that the
    # C++ computes the DFT of the windowed frame.
    n_fft, bins = int(stft.nfft), int(stft.nfft) // 2
    wave = 2 * np.pi * np.arange(n_fft)[None, :] * np.arange(n_fft)[:, None] / n_fft
    for kind, values in (("real", np.cos(wave)), ("image", np.sin(wave))):
        kernel = values.astype(np.float32).T[: stft.length, :bins] * stft.window[:, None]
        assert np.array_equal(take(f"spec.torchfbank.2.{kind}_kernel_pt")[:, 0, :], kernel.T), kind
    filterbank = take("spec.torchfbank.2.melbanks_pt")[:, :, 0]
    assert filterbank.shape == (backbone.F, bins)
    w.add_uint32("fastconformer.speaker.frontend.n_fft", n_fft)
    w.add_uint32("fastconformer.speaker.frontend.hop_length", int(stft.shift))
    w.add_float32("fastconformer.speaker.frontend.preemphasis", float(emphasis.coef))
    w.add_float32("fastconformer.speaker.frontend.eps", eps)
    add("spk.frontend.window", stft.window)
    add("spk.frontend.filterbank", filterbank)

    # The enrollment's length in samples, which embed_speaker() takes from MIN_ENROLLMENT_SECONDS to
    # MAX_ENROLLMENT_SECONDS.
    rate = int(featurizer.sample_rate)
    assert speaker.dim == net.embed_dim
    limits = [haas_speaker.MIN_ENROLLMENT_SECONDS * rate, haas_speaker.MAX_ENROLLMENT_SECONDS * rate]
    assert all(float(n).is_integer() for n in limits)
    w.add_uint32("fastconformer.speaker.min_samples", int(limits[0]))
    w.add_uint32("fastconformer.speaker.max_samples", int(limits[1]))
    # The guard of the voiceprint's norm, a literal of SpeakerEmbedder.forward(): e / e.norm().clamp_min(1e-9).
    assert "clamp_min(1e-9)" in inspect.getsource(haas_speaker.SpeakerEmbedder.forward)
    w.add_float32("fastconformer.speaker.norm_guard", 1e-9)

    # The stages: each strides the frequency and the time of the weighted sum of the feature maps before it, sums
    # (freq_stride, cumulative time stride) patches with a grouped convolution of compress_tconvs' groups, runs its 2D
    # blocks, projects back where it expanded the channels, and runs a time block on its output in one dimension, which
    # is upsampled back to every frame and group normalized.
    stages = backbone.stages_setup
    assert all([tuple(k) for k in kernels] == [(3, 3)] and red is not None for _, _, _, kernels, red in stages)
    add_array("fastconformer.speaker.freq_strides", [int(s[0][0]) for s in stages], GGUFValueType.INT32)
    add_array("fastconformer.speaker.time_strides", [int(s[0][1]) for s in stages], GGUFValueType.INT32)
    add_array("fastconformer.speaker.blocks", [int(s[1]) for s in stages], GGUFValueType.INT32)
    first = backbone.stage0[-3]
    att = first.tcm[-1]
    # The widths of the time block's depthwise convolutions, 4 ConvNeXt-like blocks before its transformer layer.
    tcm_kernels = [int(block.dwconvs[0].kernel_size[0]) for block in first.tcm[:-1]]
    add_array("fastconformer.speaker.tcm_kernels", tcm_kernels, GGUFValueType.INT32)
    w.add_uint32("fastconformer.speaker.num_heads", int(att.attention.num_heads))
    # Every layer norm (the stem's, the time blocks' and the transformer layers') has the eps of LayerNorm's default in
    # layers/layernorm.py and TransformerEncoderLayer's ln_eps; every group norm, the agg_gnorm one of C groups,
    # GroupNorm's default.
    norms = [m for m in net.modules() if isinstance(m, (layernorm.LayerNorm, torch.nn.LayerNorm))]
    groups = [m for m in net.modules() if isinstance(m, torch.nn.GroupNorm)]
    assert len({m.eps for m in norms}) == 1 and len({m.eps for m in groups}) == 1
    assert all(m.num_groups == backbone.C for m in groups)
    w.add_float32("fastconformer.speaker.layer_norm_eps", float(norms[0].eps))
    w.add_float32("fastconformer.speaker.group_norm_eps", float(groups[0].eps))
    w.add_uint32("fastconformer.speaker.group_norm_groups", int(backbone.C))
    # The guard of ASTP's standard deviations, a literal of its forward(): the context's sqrt(var + 1e-7) and the
    # pooled sqrt(var.clamp(min=1e-7)).
    source = inspect.getsource(poolings.ASTP.forward)
    assert "+ 1e-7" in source and "clamp(min=1e-7)" in source
    w.add_float32("fastconformer.speaker.pool_std_guard", 1e-7)

    add("spk.stem.weight", kernel_2d("backbone.stem.0.weight"))
    add("spk.stem.bias", take("backbone.stem.0.bias"))
    assert backbone.stem[0].padding == "same" and backbone.stem[1].data_format == "channels_first"
    add("spk.stem_norm.weight", take("backbone.stem.1.weight"))
    add("spk.stem_norm.bias", take("backbone.stem.1.bias"))
    add("spk.stem_gnorm.weight", take("backbone.stem_gnorm.weight"))
    add("spk.stem_gnorm.bias", take("backbone.stem_gnorm.bias"))
    c, stride_t = backbone.C, 1
    for i, ((sf, st), blocks, _, _, _) in enumerate(stages):
        s, o, layers = f"backbone.stage{i}.", f"spk.stage.{i}.", list(getattr(backbone, f"stage{i}"))
        stride_t *= st
        add(o + "mix", mix(s + "0.w"))
        down = layers[2]
        assert down.kernel_size == down.stride == (sf, stride_t) and down.padding == (0, 0)
        # The grouped convolution [out, in / groups, sf, time stride] as [taps, in / groups, out / groups, groups]: for
        # each tap (frequency first) and input of a group, the weight of each output of every group.
        expanded, g = down.out_channels, down.groups
        weight = take(s + "2.weight").reshape(g, expanded // g, c // g, sf, stride_t)
        add(o + "down.weight", weight.transpose(3, 4, 2, 1, 0).reshape(sf * stride_t, c // g, expanded // g, g))
        add(o + "down.bias", take(s + "2.bias"))
        c *= sf
        for b in range(blocks):
            block, r, ob = layers[3 + b].conv_block, s + f"{3 + b}.conv_block.", o + f"blk.{b}."
            assert type(block) is resblocks.ResBasicBlock and type(block.se) is torch.nn.Identity
            assert type(block.downsample) is torch.nn.Identity
            assert block.conv1.groups == block.conv2.groups == expanded and block.conv1.padding == block.conv2.padding == (1, 1)
            add(ob + "dw1.weight", kernel_2d(r + "conv1.weight"))
            add(ob + "pw1.weight", take(r + "conv1pw.weight")[:, :, 0, 0])
            add(ob + "pw1.bias", take(r + "conv1pw.bias"))
            # The batch norm after the ReLU stays a scale and a shift: the zeros the next convolution pads with are not
            # shifted.
            scale, shift = folded(r + "bn1.", block.bn1)
            add(ob + "bn1.scale", scale)
            add(ob + "bn1.shift", shift)
            add(ob + "dw2.weight", kernel_2d(r + "conv2.weight"))
            scale, shift = folded(r + "bn2.", block.bn2)
            add(ob + "pw2.weight", take(r + "conv2pw.weight")[:, :, 0, 0] * scale[:, None])
            add(ob + "pw2.bias", take(r + "conv2pw.bias") * scale + shift)
        if expanded != c:
            proj = layers[3 + blocks]
            scale, shift = folded(s + f"{3 + blocks}.1.", proj[1])
            add(o + "proj.weight", take(s + f"{3 + blocks}.0.weight")[:, :, 0, 0] * scale[:, None])
            add(o + "proj.bias", take(s + f"{3 + blocks}.0.bias") * scale + shift)
        tcm, t = layers[-3], s + f"{len(layers) - 3}."
        assert type(tcm) is redim_blocks.TimeContextBlock1d and type(layers[-2]) is torch.nn.Upsample
        assert layers[-2].mode == "nearest" and layers[-2].scale_factor == stride_t
        add(o + "red.weight", take(t + "red_dim_conv.0.weight")[:, :, 0])
        add(o + "red.bias", take(t + "red_dim_conv.0.bias"))
        add(o + "red_norm.weight", take(t + "red_dim_conv.1.weight"))
        add(o + "red_norm.bias", take(t + "red_dim_conv.1.bias"))
        for j, block in enumerate(tcm.tcm[:-1]):
            r = t + f"tcm.{j}."
            assert type(block) is convnext.ConvNeXtLikeBlock and block.norm_placement == "mid" and not block.ws
            assert len(block.dwconvs) == 1 and block.dwconvs[0].kernel_size[0] == tcm_kernels[j]
            assert block.dwconvs[0].padding == "same" and block.dwconvs[0].dilation == (1,)
            assert type(block.act) is torch.nn.GELU and block.act.approximate == "none"
            scale, shift = folded(r + "norm.", block.norm)
            add(o + f"conv.{j}.dw.weight", take(r + "dwconvs.0.weight")[:, 0, :] * scale[:, None])
            add(o + f"conv.{j}.dw.bias", take(r + "dwconvs.0.bias") * scale + shift)
            add(o + f"conv.{j}.pw.weight", take(r + "pwconv1.weight")[:, :, 0])
            add(o + f"conv.{j}.pw.bias", take(r + "pwconv1.bias"))
        layer, r = tcm.tcm[-1], t + f"tcm.{len(tcm.tcm) - 1}."
        assert type(layer) is redim_attention.TransformerEncoderLayer and not layer.channel_last
        assert type(layer.feed_forward.intermediate_act_fn) is redim_attention.NewGELUActivation
        assert layer.attention.num_heads == att.attention.num_heads and not layer.attention.qk_norm and not layer.attention.qk_rope
        for src, dst in (("attention.q_proj", "attn_q"), ("attention.k_proj", "attn_k"), ("attention.v_proj", "attn_v"),
                         ("attention.out_proj", "attn_out"), ("layer_norm", "attn_norm"),
                         ("feed_forward.intermediate_dense", "ff_up"), ("feed_forward.output_dense", "ff_down"),
                         ("final_layer_norm", "ff_norm")):
            add(o + dst + ".weight", take(r + src + ".weight"))
            add(o + dst + ".bias", take(r + src + ".bias"))
        add(o + "exp.weight", take(t + "exp_dim_conv.weight")[:, :, 0])
        add(o + "exp.bias", take(t + "exp_dim_conv.bias"))
        add(o + "gnorm.weight", take(s + f"{len(layers) - 1}.weight"))
        add(o + "gnorm.bias", take(s + f"{len(layers) - 1}.bias"))
    add("spk.mix", mix("backbone.fin_wght1d.w"))
    add("spk.head.weight", take("backbone.head.weight")[:, :, 0, 0])
    add("spk.head.bias", take("backbone.head.bias"))
    add("spk.pool.att1.weight", take("pool.linear1.weight")[:, :, 0])
    add("spk.pool.att1.bias", take("pool.linear1.bias"))
    add("spk.pool.att2.weight", take("pool.linear2.weight")[:, :, 0])
    add("spk.pool.att2.bias", take("pool.linear2.bias"))
    # The batch norm before the linear layer folded into it.
    scale, shift = folded("bn.", net.bn)
    linear = take("linear.weight").astype(np.float64)
    add("spk.out.weight", linear * scale[None, :])
    add("spk.out.bias", linear @ shift + take("linear.bias"))
    present = {k for k in sd if k.startswith("speaker_embedder.")}
    assert taken == present, sorted(taken ^ present)

    # The SHA-256 a voice file carries, over the checkpoint's speaker network as it is: for each tensor in ascending
    # order of its name, the name in UTF-8, a 0 byte, the number of dimensions as a little-endian u32, each dimension as
    # a little-endian u64, and the values as little-endian float32 in row-major order.
    digest = hashlib.sha256()
    for name in sorted(present):
        values = np.ascontiguousarray(sd[name], dtype="<f4")
        digest.update(name.encode("utf-8") + b"\0")
        digest.update(struct.pack("<I", values.ndim) + struct.pack(f"<{values.ndim}Q", *values.shape))
        digest.update(values.tobytes())
    w.add_string("fastconformer.speaker.sha256", digest.hexdigest())

    # Focus mode's FiLM (SpeakerModulation, applied by _film_hook before each conditioned conformer layer): a Linear of
    # the voiceprint whose first d_model outputs are gamma and the rest beta, and the layer's input x, after the input
    # scaling, becomes x + x * gamma + beta, in float32.
    condition = model.cfg.speaker_condition
    assert str(condition.get("kind", "film")) == "film" and int(condition.embedding_dim) == speaker.dim
    assert "y = xf + xf * gamma[:, None, :] + beta[:, None, :]" in inspect.getsource(haas_speaker.SpeakerModulation.forward)
    assert '"x": modulation(layer, x, emb, mask)' in inspect.getsource(haas_speaker._film_hook)
    film_layers = [int(i) for i in model.speaker_layers]
    add_array("fastconformer.speaker.film_layers", film_layers, GGUFValueType.INT32)
    for i in film_layers:
        assert sd[f"speaker_modulation.proj.{i}.weight"].shape == (2 * d, speaker.dim)
        add(f"film.{i}.weight", sd[f"speaker_modulation.proj.{i}.weight"])
        add(f"film.{i}.bias", sd[f"speaker_modulation.proj.{i}.bias"])
    modulation = {k for k in sd if k.startswith("speaker_modulation.")}
    assert modulation == {f"speaker_modulation.proj.{i}.{p}" for i in film_layers for p in ("weight", "bias")}, sorted(modulation)

# The model's identity and languages in the GGUF specification's general keys, which name the file. They follow the
# tensors, whose parameters give a size label the name does not, and then go first after general.architecture, since
# GGUFWriter writes the keys in the order they were added.
parts = NAMES[args.model]
label = parts["size_label"] or size_label(*w.get_total_parameter_count())
repository = f"https://huggingface.co/{pin['repository']}"
w.add_name(pin["repository"].split("/")[1])
w.add_organization(pin["repository"].split("/")[0])
w.add_basename(parts["basename"])
w.add_size_label(label)
if parts["finetune"]:
    w.add_finetune(parts["finetune"])
if parts["version"]:
    w.add_version(parts["version"])
w.add_license(LICENSES[args.model])
if LICENSES[args.model] in LICENSE_REFS:
    w.add_license_name(LICENSE_REFS[LICENSES[args.model]][0])
    w.add_license_link(LICENSE_REFS[LICENSES[args.model]][1])
w.add_source_url(f"{repository}/tree/{pin['revision']}")
w.add_source_repo_url(repository)
w.add_file_type(LlamaFileType.ALL_F32)
w.add_languages(sorted(LANGUAGES[args.model]))
w.kv_data[0] = dict(sorted(w.kv_data[0].items(), key=lambda item: not item[0].startswith("general.")))

path = os.path.join(args.out_dir, naming_convention(None, parts["basename"], parts["finetune"], parts["version"], label, "f32") + ".gguf")
w.write_header_to_file(path)
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()
print("wrote", path)
