#include "layout.h"

#include <algorithm>
#include <string>
#include <vector>

#include "error.h"
#include "zipformer-parts.h"

namespace chibi_asr_v2 {

namespace {

/**
 * How the layout stores a tensor in a file of each weight type: a matrix of a linear layer or an embedding, which
 * ggml_mul_mat() and ggml_get_rows() alone read, in the file's type, and the convolution kernels, the edges' scales, the
 * norms, the biases, the frontend's filters and the rest in F32.
 */
const Storage kMatrix = quantized_storage({{GGML_TYPE_F32, "0.21.0"},
                                           {GGML_TYPE_F16, "0.21.0"},
                                           {GGML_TYPE_Q8_0, "0.21.0"},
                                           {GGML_TYPE_Q6_K, "0.21.0"},
                                           {GGML_TYPE_Q5_K, "0.21.0"},
                                           {GGML_TYPE_Q4_K, "0.21.0"}});
const Storage kF32 = float32_storage();

/**
 * The stateless decoder's and the joiner's matrices, 2.8 MB of a file in Q8_0: as kMatrix, but in Q8_0 in a file of Q6_K or
 * Q5_K, which then writes more texts as F32 does. A file whose bytes are mostly Q8_0 is not one of a K-quant, and
 * speech_quantize() refuses to write it: a Q4_K file with these in Q8_0, and a Q5_K one with enc.proj in it as well.
 */
const Storage kTransducer = q8_0_in(kMatrix, {GGML_TYPE_Q6_K, GGML_TYPE_Q5_K});

/** The ConvNeXt block's depthwise convolution of 7 by 7. */
constexpr int64_t kConvNextWidth = 7;

void require(bool condition, const ModelFile & m, const std::string & what) {
    if (!condition) throw Error(Fault::File, m.path() + ": " + what + "; " + m.remedy());
}

/** Whether every value of `values` is above 0. */
bool positive(const std::vector<int32_t> & values) {
    return std::all_of(values.begin(), values.end(), [](int32_t v) { return v > 0; });
}

std::vector<TensorSpec> tensors(const ModelFile & m) {
    check_model_keys(m, "recognition", "checked");
    const std::string p = "chibi-asr-v2.";
    const int n_fft = m.size(p + "frontend.n_fft");
    const int64_t hop = m.size(p + "frontend.hop_samples");
    m.f32(p + "frontend.log_floor");
    const int64_t window = m.width("fe.window", 0), mels = m.width("fe.mean", 0), bins = zipformer::conv_bins(mels);
    require(window <= n_fft && n_fft % 2 == 0, m, "chibi-asr-v2.frontend.n_fft is odd or shorter than fe.window");
    require(bins > 0, m, "the mel bins of fe.mean leave the encoder's convolutions none");
    const int chunk = m.size(p + "audio.chunk_samples"), search = m.size(p + "audio.split_search_samples");
    m.size(p + "audio.split_window_samples");
    require(search <= chunk, m, "chibi-asr-v2.audio.split_search_samples exceeds chibi-asr-v2.audio.chunk_samples");

    const int stacks = m.count(p + "encoder.num_stacks");
    const std::vector<int32_t> layers = m.i32_array(p + "encoder.stack_layers"), heads = m.i32_array(p + "encoder.stack_heads");
    const std::vector<int32_t> kernels = m.i32_array(p + "encoder.stack_kernels"), factors = m.i32_array(p + "encoder.stack_factors");
    for (const auto * array : {&layers, &heads, &kernels, &factors}) {
        require((int) array->size() == stacks && positive(*array), m,
                "an array of chibi-asr-v2.encoder.stack_* does not give each of chibi-asr-v2.encoder.num_stacks stacks a positive value");
    }
    require(std::all_of(kernels.begin(), kernels.end(), [](int32_t k) { return k % 2 == 1; }), m,
            "a kernel of chibi-asr-v2.encoder.stack_kernels is even");
    const int query = m.size(p + "encoder.query_width"), value = m.size(p + "encoder.value_width"), pos = m.size(p + "encoder.pos_width");
    for (const char * swoosh : {"encoder.swoosh_l", "encoder.swoosh_r"}) {
        require(m.f32_array(p + swoosh).size() == 3, m, p + swoosh + " does not hold a shift, a slope and an offset");
    }
    // A chunk is whole frames of every stack's rate, two of its frames are one of the encoder's, and the frames it sees
    // of the past are whole frames too.
    const int frames = m.size(p + "streaming.chunk_frames"), left = m.size(p + "streaming.left_frames");
    require(frames % 2 == 0 && std::all_of(factors.begin(), factors.end(), [&](int32_t f) { return frames % f == 0 && left % f == 0; }), m,
            "chibi-asr-v2.streaming.chunk_frames is odd, or it or chibi-asr-v2.streaming.left_frames is not whole frames of a stack");

    const int groups = m.size(p + "decoder.groups");
    const uint32_t blank = m.u32(p + "decoder.blank_id");
    const std::vector<int32_t> context = m.i32_array(p + "decoder.initial_context");
    const int64_t vocab = (int64_t) m.str_array(p + "tokenizer.tokens").size();
    require(blank < vocab, m, "chibi-asr-v2.decoder.blank_id is not a token of chibi-asr-v2.tokenizer.tokens");
    require(context.size() == 2 && std::all_of(context.begin(), context.end(), [&](int32_t t) { return t >= -1 && t < vocab; }), m,
            "chibi-asr-v2.decoder.initial_context does not hold two tokens, each -1 or one of chibi-asr-v2.tokenizer.tokens");
    for (const char * listed : {"tokenizer.fillers", "tokenizer.filler_before"}) {
        const std::vector<int32_t> ids = m.i32_array(p + listed);
        require(std::all_of(ids.begin(), ids.end(), [&](int32_t t) { return t >= 0 && t < vocab; }), m,
                p + listed + " holds a token that chibi-asr-v2.tokenizer.tokens does not");
    }
    m.size(p + "decoder.frame_ms");
    // The shortest audio is one sample, whose features are those of the silence after it.
    const int64_t shortest = 1 + m.size(p + "decoder.tail_frames") * hop;
    require(shortest >= window && zipformer::conv_frames((shortest - window) / hop + 1) > 0, m,
            "chibi-asr-v2.decoder.tail_frames of silence after one sample are fewer frames than the encoder's convolutions take");
    m.size(p + "decoder.padding_frames");
    m.boolean(p + "decoder.write_fillers");
    m.str_array(p + "segment.breaks");
    const std::vector<int32_t> beams = m.i32_array(p + "decoder.beam_sizes");
    require(!beams.empty() && beams[0] == 1 && std::is_sorted(beams.begin(), beams.end()), m,
            "chibi-asr-v2.decoder.beam_sizes does not rise from 1, greedy decoding");
    for (const char * chosen : {"decoder.blank_penalties_stream", "decoder.blank_penalties_full", "decoder.word_scores"}) {
        require(m.f32_array(p + chosen).size() == beams.size(), m, p + chosen + " does not give each of chibi-asr-v2.decoder.beam_sizes a value");
    }
    require(std::find(beams.begin() + 1, beams.end(), m.size(p + "decoder.default_beam_size")) != beams.end(), m,
            "chibi-asr-v2.decoder.default_beam_size is not a width above 1 of chibi-asr-v2.decoder.beam_sizes");

    // The widths no key gives are those of tensors: the convolutions' channels, each stack's layers', the decoder's and
    // the joiner's.
    const int64_t c0 = m.width("emb.conv0.weight", 3), c1 = m.width("emb.conv1.weight", 3), c2 = m.width("emb.conv2.weight", 3);
    const int64_t convnext = m.width("emb.pw1.weight", 1), d0 = m.width("emb.out.weight", 1);
    const int64_t width = m.width("enc.proj.weight", 0), joint = m.width("enc.proj.weight", 1);
    const int64_t encoding = m.width("stk.0.blk.0.attn_pos.weight", 0);
    require(encoding % 2 == 0, m, "the position encoding of stk.0.blk.0.attn_pos.weight is of an odd width");
    require(joint % groups == 0, m, "chibi-asr-v2.decoder.groups does not divide the decoder's width");

    std::vector<TensorSpec> t = {{"fe.window", {window}, kF32},
                                 {"fe.filterbank", {n_fft / 2 + 1, mels}, kF32},
                                 {"fe.mean", {mels}, kF32},
                                 {"fe.std", {mels}, kF32},
                                 {"emb.conv0.weight", {zipformer::kConvWidth, zipformer::kConvWidth, 1, c0}, kF32},
                                 {"emb.conv0.bias", {c0}, kF32},
                                 {"emb.conv1.weight", {zipformer::kConvWidth, zipformer::kConvWidth, c0, c1}, kF32},
                                 {"emb.conv1.bias", {c1}, kF32},
                                 {"emb.conv2.weight", {zipformer::kConvWidth, zipformer::kConvWidth, c1, c2}, kF32},
                                 {"emb.conv2.bias", {c2}, kF32},
                                 {"emb.dw.weight", {kConvNextWidth, kConvNextWidth, 1, c2}, kF32},
                                 {"emb.dw.bias", {c2}, kF32},
                                 {"emb.pw1.weight", {c2, convnext}, kMatrix},
                                 {"emb.pw1.bias", {convnext}, kF32},
                                 {"emb.pw2.weight", {convnext, c2}, kMatrix},
                                 {"emb.pw2.bias", {c2}, kF32},
                                 {"emb.out.weight", {c2 * bins, d0}, kMatrix},
                                 {"emb.out.bias", {d0}, kF32},
                                 {"emb.norm.bias", {d0}, kF32},
                                 {"emb.norm.scale", {1}, kF32},
                                 {"out.downsample", {2}, kF32},
                                 {"enc.proj.weight", {width, joint}, kMatrix},
                                 {"enc.proj.bias", {joint}, kF32},
                                 {"dec.embd", {joint, vocab}, kTransducer},
                                 {"dec.conv.weight", {(int64_t) context.size(), joint / groups, joint}, kF32},
                                 {"dec.proj.weight", {joint, joint}, kTransducer},
                                 {"dec.proj.bias", {joint}, kF32},
                                 {"joint.out.weight", {joint, vocab}, kTransducer},
                                 {"joint.out.bias", {vocab}, kF32}};
    for (int s = 0; s < stacks; s++) {
        const std::string k = "stk." + std::to_string(s) + ".", first = k + "blk.0.";
        const int64_t d = m.width(first + "norm.bias", 0), nonlin = m.width(first + "nonlin_out.weight", 0), taps = kernels[(size_t) s];
        const int64_t h = heads[(size_t) s];
        // The encoder's output is the last stack's.
        require((s > 0 || d == d0) && (s + 1 < stacks || d == width), m, "the first stack is not as wide as the convolutions' output, or the last as the encoder's");
        if (factors[(size_t) s] > 1) add_block(t, k, {{"downsample", {factors[(size_t) s]}, kF32}, {"combiner", {d}, kF32}});
        std::vector<TensorSpec> layer = {{"attn_qkp.weight", {d, h * (2 * query + pos)}, kMatrix},
                                         {"attn_qkp.bias", {h * (2 * query + pos)}, kF32},
                                         {"attn_pos.weight", {encoding, h * pos}, kMatrix},
                                         {"nonlin_in.weight", {d, 3 * nonlin}, kMatrix},
                                         {"nonlin_in.bias", {3 * nonlin}, kF32},
                                         {"nonlin_out.weight", {nonlin, d}, kMatrix},
                                         {"nonlin_out.bias", {d}, kF32},
                                         {"norm.bias", {d}, kF32},
                                         {"norm.scale", {1}, kF32},
                                         {"bypass_mid", {d}, kF32},
                                         {"bypass", {d}, kF32}};
        for (const char * i : {"1", "2"}) {
            const std::string a = std::string("attn") + i, c = std::string("conv") + i;
            layer.insert(layer.end(), {{a + "_v.weight", {d, h * value}, kMatrix},
                                       {a + "_v.bias", {h * value}, kF32},
                                       {a + "_out.weight", {h * value, d}, kMatrix},
                                       {a + "_out.bias", {d}, kF32},
                                       {c + "_in.weight", {d, 2 * d}, kMatrix},
                                       {c + "_in.bias", {2 * d}, kF32},
                                       {c + "_causal.weight", {d, taps / 2 + 1}, kF32},
                                       {c + "_causal.bias", {d}, kF32},
                                       {c + "_chunk.weight", {d, taps}, kF32},
                                       {c + "_chunk.bias", {d}, kF32},
                                       {c + "_first", {d, taps}, kF32},
                                       {c + "_last", {d, taps}, kF32},
                                       {c + "_out.weight", {d, d}, kMatrix},
                                       {c + "_out.bias", {d}, kF32}});
        }
        for (const char * i : {"1", "2", "3"}) {
            const std::string f = std::string("ffn") + i;
            const int64_t inner = m.width(first + f + "_up.weight", 1);
            layer.insert(layer.end(), {{f + "_up.weight", {d, inner}, kMatrix},
                                       {f + "_up.bias", {inner}, kF32},
                                       {f + "_down.weight", {inner, d}, kMatrix},
                                       {f + "_down.bias", {d}, kF32}});
        }
        for (int l = 0; l < layers[(size_t) s]; l++) {
            for (const TensorSpec & spec : layer) t.push_back({k + "blk." + std::to_string(l) + "." + spec.name, spec.shape, spec.storage});
        }
    }
    return t;
}

}  // namespace

const Layout layout = {"chibi-asr-v2", 1,
                       "convert it again with reference/chibi-asr-v2/convert.py, or download it again from its Hugging Face repository", tensors};

}  // namespace chibi_asr_v2
