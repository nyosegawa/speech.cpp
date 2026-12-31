"""Converts chibi-asr-v2's released checkpoint to the one GGUF file the C++ port reads.

usage: uv run python convert.py <checkpoint folder> <out dir>

Writes chibi-asr-<size>-v2-F32.gguf, named under GGUF's naming convention, in layout 1: the log-mel's window, filters
and normalization, the encoder (its convolutions, its six Zipformer2 stacks with their downsampling weights and
combiners, and the downsampling of its output), the joiner's projection of it, the stateless predictor and the joiner,
the vocabulary with the tokens that write a filler and those one can follow, what the development sets chose for each
beam, every other constant of config.json that the C++ reads, and the model's identity in the GGUF specification's
general keys.

Tensor shapes follow ggml, whose ne[0] is the last numpy axis: a linear layer's [out, in] weight and a convolution's
kernel are written as PyTorch holds them. The joint projections of the checkpoint (an attention's query, key and
position; a convolution module's values and gate; a nonlinear attention's gate, values and output) stay one matrix. What
the C++ uses in another form is written in that form: a depthwise kernel along time and the scales of a chunk's edges
with their channels fastest, the weights of each downsampling after their softmax, and each norm's scale after its
exponential. Every tensor of the checkpoint is written. The credits of the training data in config.json are not: they
are on the model's card.

Every tensor is written in float32; `speech quantize` makes the other weight types of the file, each tensor in the type
src/families/chibi-asr-v2/layout.cpp gives it.
"""

import argparse
import os

import numpy as np
from chibi_asr_v2 import config as checkpoint
from chibi_asr_v2.audio import mel_filters
from chibi_asr_v2.infer import FILLER_BEFORE
from gguf import GGUFValueType, GGUFWriter, LlamaFileType, naming_convention, size_label

import pins

ARCH = "chibi-asr-v2"
# Each layout this converter has written, with the first release of speech.cpp whose reader takes it; it writes the last.
RELEASES = {1: "0.21.0"}
LAYOUT = max(RELEASES)

parser = argparse.ArgumentParser()
parser.add_argument("checkpoint")
parser.add_argument("out_dir")
args = parser.parse_args()
os.makedirs(args.out_dir, exist_ok=True)

config, state = checkpoint.read(pins.checked(args.checkpoint))
state = {name: tensor.numpy() for name, tensor in state.items()}
net, audio, decoding = config.network, config.audio, config.decoding
w = GGUFWriter(None, ARCH)


def key(name):
    return f"{ARCH}.{name}"


def add(name, data):
    w.add_tensor(name, np.ascontiguousarray(data, dtype=np.float32))


def add_array(name, values, element):
    w.add_key_value(key(name), list(values), GGUFValueType.ARRAY, sub_type=element)


def take(name):
    """The checkpoint's tensor `name`, which is then written."""
    return state.pop(name)


def copy(source, name):
    add(name, take(source))


def linear(source, name):
    copy(source + ".weight", name + ".weight")
    copy(source + ".bias", name + ".bias")


def norm(source, name):
    """A BiasNorm: its bias, and the exponential of its log_scale, by which it multiplies x over the RMS of x - bias."""
    copy(source + ".bias", name + ".bias")
    add(name + ".scale", np.exp(take(source + ".log_scale")).reshape(1))


def softmax(x):
    e = np.exp(x.astype(np.float64) - x.max())
    return e / e.sum()


w.add_uint32("speech.layout", LAYOUT)
w.add_string("speech.requires", RELEASES[LAYOUT])
w.add_string("speech.task", "recognition")
w.add_uint32("speech.sample_rate", audio.sample_rate)
# The model has no input for a language; a request's is only checked against general.languages.
w.add_string("speech.language_use", "checked")

# The log-mel of audio.py's Frontend: a window of 25 ms every 10 ms from the first sample on, padded to n_fft, its power
# spectrum through triangles on the HTK mel scale, the log of each with log_floor added, normalized by the training
# data's mean and deviation of each band.
w.add_uint32(key("frontend.n_fft"), audio.n_fft)
w.add_uint32(key("frontend.hop_samples"), audio.hop)
w.add_float32(key("frontend.log_floor"), audio.log_floor)
# torch.hann_window(), whose window is periodic.
add("fe.window", 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(audio.window) / audio.window))
add("fe.filterbank", mel_filters(audio).numpy().T)
copy("frontend.mean", "fe.mean")
copy("frontend.std", "fe.std")

# The convolutions before the encoder, whose keys in the checkpoint are their places in icefall's Sequential.
for i, place in enumerate((0, 4, 7)):
    linear(f"encoder_embed.conv.{place}", f"emb.conv{i}")
linear("encoder_embed.convnext.depthwise_conv", "emb.dw")
for i in (1, 2):
    weight = take(f"encoder_embed.convnext.pointwise_conv{i}.weight")
    assert weight.shape[2:] == (1, 1)
    add(f"emb.pw{i}.weight", weight[:, :, 0, 0])
    copy(f"encoder_embed.convnext.pointwise_conv{i}.bias", f"emb.pw{i}.bias")
linear("encoder_embed.out", "emb.out")
norm("encoder_embed.out_norm", "emb.norm")

for s, stack in enumerate(net.stacks):
    source, k = f"encoder.encoders.{s}.", f"stk.{s}."
    if stack.downsample > 1:
        add(k + "downsample", softmax(take(source + "downsample.bias")))
        copy(source + "out_combiner.bypass_scale", k + "combiner")
        source += "encoder."
    for l in range(stack.layers):
        a, b = f"{source}layers.{l}.", f"{k}blk.{l}."
        linear(a + "self_attn_weights.in_proj", b + "attn_qkp")
        copy(a + "self_attn_weights.linear_pos.weight", b + "attn_pos.weight")
        for i in (1, 2):
            linear(a + f"self_attn{i}.in_proj", b + f"attn{i}_v")
            linear(a + f"self_attn{i}.out_proj", b + f"attn{i}_out")
        linear(a + "nonlin_attention.in_proj", b + "nonlin_in")
        linear(a + "nonlin_attention.out_proj", b + "nonlin_out")
        for i in (1, 2, 3):
            linear(a + f"feed_forward{i}.in_proj", b + f"ffn{i}_up")
            linear(a + f"feed_forward{i}.out_proj", b + f"ffn{i}_down")
        for i in (1, 2):
            c, o = a + f"conv_module{i}.", b + f"conv{i}_"
            linear(c + "in_proj", o + "in")
            linear(c + "out_proj", o + "out")
            # Kernels of [taps, 1, channels] to [taps, channels], and the edges' scales of [2, channels, taps] apart.
            for part, name in (("causal_conv", "causal"), ("chunkwise_conv", "chunk")):
                add(o + name + ".weight", take(c + f"depthwise_conv.{part}.weight")[:, 0].T)
                copy(c + f"depthwise_conv.{part}.bias", o + name + ".bias")
            first, last = take(c + "depthwise_conv.chunkwise_conv_scale")
            add(o + "first", first.T)
            add(o + "last", last.T)
        norm(a + "norm", b + "norm")
        copy(a + "bypass_mid.bypass_scale", b + "bypass_mid")
        copy(a + "bypass.bypass_scale", b + "bypass")
add("out.downsample", softmax(take("encoder.downsample_output.bias")))
w.add_uint32(key("encoder.num_stacks"), len(net.stacks))
add_array("encoder.stack_factors", [s.downsample for s in net.stacks], GGUFValueType.INT32)
add_array("encoder.stack_layers", [s.layers for s in net.stacks], GGUFValueType.INT32)
add_array("encoder.stack_heads", [s.heads for s in net.stacks], GGUFValueType.INT32)
add_array("encoder.stack_kernels", [s.kernel for s in net.stacks], GGUFValueType.INT32)
w.add_uint32(key("encoder.query_width"), net.query_head_dim)
w.add_uint32(key("encoder.value_width"), net.value_head_dim)
w.add_uint32(key("encoder.pos_width"), net.pos_head_dim)
# log(1 + exp(x - shift)) - slope * x - offset, each activation's three constants in that order.
for name, swoosh in (("swoosh_l", net.swoosh_l), ("swoosh_r", net.swoosh_r)):
    add_array(f"encoder.{name}", [swoosh.shift, swoosh.slope, swoosh.offset], GGUFValueType.FLOAT32)

# The frames of 20 ms a stream's encoder reads at a time, and those of the past its attention sees.
w.add_uint32(key("streaming.chunk_frames"), config.stream.chunk)
w.add_uint32(key("streaming.left_frames"), config.stream.left)

# speech.cpp's own cut of long audio: the package recognizes a whole utterance of any length at once, whose attention
# takes memory with the square of it. Audio up to a chunk is recognized as the package does; longer audio is cut at the
# quietest 0.1 s of the last 5 s of each chunk.
w.add_uint32(key("audio.chunk_samples"), 60 * audio.sample_rate)
w.add_uint32(key("audio.split_search_samples"), 5 * audio.sample_rate)
w.add_uint32(key("audio.split_window_samples"), audio.sample_rate // 10)

# The joiner's projection of the encoder's output, the stateless predictor (an embedding of the last two tokens, a
# grouped convolution over them with a ReLU, and the joiner's projection of it) and the joiner.
linear("joiner.encoder_proj", "enc.proj")
copy("decoder.embedding.weight", "dec.embd")
copy("decoder.conv.weight", "dec.conv.weight")
linear("joiner.decoder_proj", "dec.proj")
linear("joiner.output_linear", "joint.out")
assert net.predictor_dim % net.predictor_group == 0 and net.predictor_context == 2
w.add_uint32(key("decoder.groups"), net.predictor_dim // net.predictor_group)
w.add_uint32(key("decoder.blank_id"), 0)
# search.py's history(): before the first token the predictor hears nothing (-1) and then one blank.
add_array("decoder.initial_context", [-1, 0], GGUFValueType.INT32)
w.add_uint32(key("decoder.frame_ms"), 2 * audio.hop * net.output_downsample * 1000 // audio.sample_rate)
# Frames of the log-mel of silence after the audio.
w.add_uint32(key("decoder.tail_frames"), decoding.tail)
# Frames of silence after those of a whole utterance, which its encoder reads as a training batch's padding.
w.add_uint32(key("decoder.padding_frames"), decoding.padding)
# What the development sets chose for each beam width, 1 being greedy search: the penalty taken from the blank's logit
# in a stream and with full context, and the bonus of each token of a registered word, 0 where they chose none.
searches = sorted(decoding.searches, key=lambda s: s.beam)
add_array("decoder.beam_sizes", [s.beam for s in searches], GGUFValueType.INT32)
add_array("decoder.blank_penalties_stream", [s.blank_penalty.stream for s in searches], GGUFValueType.FLOAT32)
add_array("decoder.blank_penalties_full", [s.blank_penalty.full for s in searches], GGUFValueType.FLOAT32)
assert all(s.word_score is None or s.word_score > 0 for s in searches)
add_array("decoder.word_scores", [s.word_score or 0.0 for s in searches], GGUFValueType.FLOAT32)
w.add_uint32(key("decoder.default_beam_size"), decoding.beam)
w.add_bool(key("decoder.write_fillers"), decoding.write_fillers)

add_array("tokenizer.tokens", config.tokens, GGUFValueType.STRING)
add_array("tokenizer.fillers", [config.tokens.index(f) for f in config.fillers], GGUFValueType.INT32)
# The marks a filler's token can follow, besides the start of the text. The model also spells fillers in characters, and
# there infer.py's without_fillers() drops these as well.
add_array("tokenizer.filler_before", [config.tokens.index(c) for c in FILLER_BEFORE], GGUFValueType.INT32)
# speech.cpp's own segments of a recognition with times: they end after a token whose text ends in a mark that ends a
# sentence, as those of the other Japanese models do; the package gives none.
add_array("segment.breaks", ["。", "？", "！"], GGUFValueType.STRING)

assert not state, f"the checkpoint holds tensors this converter does not write: {sorted(state)}"

# The model's identity in the GGUF specification's general keys, which name the file.
label = size_label(*w.get_total_parameter_count())
repository = f"https://huggingface.co/{pins.REPOSITORY}"
w.add_name(config.name)
w.add_organization(pins.REPOSITORY.split("/")[0])
w.add_basename("chibi-asr")
w.add_size_label(label)
w.add_version("v2")
w.add_license(config.license)
w.add_source_url(f"{repository}/tree/{pins.REVISION}")
w.add_source_repo_url(repository)
w.add_file_type(LlamaFileType.ALL_F32)
w.add_languages(["ja"])
w.kv_data[0] = dict(sorted(w.kv_data[0].items(), key=lambda item: not item[0].startswith("general.")))

path = os.path.join(args.out_dir, naming_convention(None, "chibi-asr", None, "v2", label, "f32") + ".gguf")
w.write_header_to_file(path)
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()
print("wrote", path)
