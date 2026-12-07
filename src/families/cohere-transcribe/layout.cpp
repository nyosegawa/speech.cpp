#include "layout.h"

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#include "error.h"

namespace cohere_transcribe {

namespace {

/**
 * How the layout stores a tensor in a file of each weight type: a matrix of a linear layer or the token embeddings,
 * which are also the decoder's output matrix and which ggml_mul_mat() and ggml_get_rows() alone read, in the file's
 * type; the convolution kernels, which ggml's direct and depthwise convolutions read in F32 alone, the norms, the
 * biases, the frontend and the alignment heads but for their CTC matrix, in F32.
 */
const Storage kMatrix = quantized_storage({{GGML_TYPE_F32, "0.13.0"},
                                           {GGML_TYPE_F16, "0.13.0"},
                                           {GGML_TYPE_Q8_0, "0.13.0"},
                                           {GGML_TYPE_Q6_K, "0.13.0"},
                                           {GGML_TYPE_Q5_K, "0.13.0"},
                                           {GGML_TYPE_Q4_K, "0.13.0"}});
const Storage kF32 = float32_storage();

/** The width of the subsampling's convolutions, which the official module fixes and the converter checks. */
constexpr int64_t kSubsamplingWidth = 3;

void require(bool condition, const ModelFile & m, const std::string & what) {
    if (!condition) throw Error(Fault::File, m.path() + ": " + what + "; " + m.remedy());
}

/** An [i32] key of token ids, each one of `tokens` ids. */
std::vector<int32_t> token_ids(const ModelFile & m, const std::string & key, size_t tokens) {
    const std::vector<int32_t> ids = m.i32_array(key);
    require(std::all_of(ids.begin(), ids.end(), [&](int32_t id) { return id >= 0 && (size_t) id < tokens; }), m,
            key + " holds an id that is not one of the tokenizer's tokens");
    return ids;
}

/** Reads every key of the layout, checks the ones that must agree, and names the tensors they call for. */
std::vector<TensorSpec> tensors(const ModelFile & m) {
    check_model_keys(m, "recognition", "steers");
    const std::string p = "cohere-transcribe.";
    const int n_fft = m.size(p + "frontend.n_fft"), mels = m.size(p + "frontend.n_mels");
    m.size(p + "frontend.hop_length");
    for (const char * key : {"preemphasis", "log_guard", "std_guard", "dither"}) m.f32(p + "frontend." + key);
    // The frontend's real FFT packs the frame's values in pairs.
    require(n_fft % 2 == 0, m, "cohere-transcribe.frontend.n_fft is odd");
    const int chunk = m.size(p + "audio.chunk_samples"), search = m.size(p + "audio.split_search_samples");
    m.size(p + "audio.split_window_samples");
    require(search <= chunk, m, "cohere-transcribe.audio.split_search_samples exceeds cohere-transcribe.audio.chunk_samples");

    const int d = m.size(p + "encoder.d_model"), heads = m.size(p + "encoder.num_heads"), ffn = m.size(p + "encoder.ffn_dim");
    const int kernel = m.size(p + "encoder.conv_kernel"), layers = m.count(p + "encoder.num_layers");
    const int factor = m.size(p + "encoder.subsampling_factor");
    // RoPE turns pairs of a head's channels.
    require(d % heads == 0 && (d / heads) % 2 == 0, m,
            "cohere-transcribe.encoder.d_model is not a multiple of cohere-transcribe.encoder.num_heads, or a head is odd");
    require(kernel % 2 == 1, m, "cohere-transcribe.encoder.conv_kernel is not odd");
    require(factor >= 2 && (factor & (factor - 1)) == 0, m, "cohere-transcribe.encoder.subsampling_factor is not a power of 2");
    require(std::isfinite(m.f32(p + "encoder.ff_scale")), m, "cohere-transcribe.encoder.ff_scale is not finite");

    const int h = m.size(p + "decoder.hidden_size"), dec_layers = m.count(p + "decoder.num_layers");
    const int dec_heads = m.size(p + "decoder.num_heads"), kv_heads = m.size(p + "decoder.num_kv_heads");
    const int head_dim = m.size(p + "decoder.head_dim"), dec_ffn = m.size(p + "decoder.ffn_dim");
    const int vocab = m.size(p + "decoder.vocab_size");
    require(dec_heads % kv_heads == 0 && dec_heads * head_dim == h && head_dim % 2 == 0, m,
            "cohere-transcribe.decoder.num_heads is not a multiple of num_kv_heads, or its heads do not fill hidden_size");
    // ggml's RMS norm asserts an epsilon of 0 or more.
    for (const char * part : {"encoder.", "decoder."}) {
        const float eps = m.f32(p + part + "norm_eps"), theta = m.f32(p + part + "rope_theta");
        require(eps >= 0 && std::isfinite(eps) && theta > 0 && std::isfinite(theta), m,
                "cohere-transcribe." + std::string(part) + "norm_eps or rope_theta is out of range");
    }

    const std::vector<std::string> tokens = m.str_array(p + "tokenizer.tokens");
    require(tokens.size() == (size_t) vocab, m, "cohere-transcribe.tokenizer.tokens does not have a token for each of the vocabulary");
    token_ids(m, p + "tokenizer.special_ids", tokens.size());
    const size_t languages = m.str_array("general.languages").size();
    require(!token_ids(m, p + "prompt.prefix_ids", tokens.size()).empty(), m, "cohere-transcribe.prompt.prefix_ids is empty");
    require(token_ids(m, p + "prompt.language_ids", tokens.size()).size() == languages, m,
            "cohere-transcribe.prompt.language_ids does not have a token for each language of general.languages");
    const std::vector<std::string> modes = m.str_array(p + "prompt.mode_names");
    require(!modes.empty() && token_ids(m, p + "prompt.mode_ids", tokens.size()).size() == modes.size(), m,
            "cohere-transcribe.prompt.mode_ids does not have a token for each of prompt.mode_names");
    for (const char * key : {"prompt.auto_language_id", "generation.eos_id"}) {
        const int32_t id = m.i32(p + key);
        require(id >= 0 && id < vocab, m, p + key + " is not one of the tokenizer's tokens");
    }
    const int max_length = m.size(p + "generation.max_length");
    require((size_t) max_length > m.i32_array(p + "prompt.prefix_ids").size() + 2, m,
            "cohere-transcribe.generation.max_length leaves no token after the prompt");
    m.str_array(p + "output.unspaced_languages");
    require(m.i32_array(p + "output.unspaced_ranges").size() % 2 == 0, m, "cohere-transcribe.output.unspaced_ranges is not pairs");

    const int timestamp_layer = m.size(p + "alignment.word_timestamp_layer"), boundary_layer = m.size(p + "alignment.word_boundary_layer");
    require(timestamp_layer < layers && boundary_layer < layers, m, "an alignment head reads a layer the encoder does not have");
    const int align_kernel = m.size(p + "alignment.kernel_size");
    const size_t blocks = m.i32_array(p + "alignment.dilations").size();
    m.size(p + "alignment.window_frames");
    m.f32(p + "alignment.penalty");
    m.size(p + "alignment.min_duration_frames");
    const std::vector<std::string> align_tokens = m.str_array(p + "alignment.tokenizer.tokens");
    m.str_array(p + "alignment.tokenizer.merges");
    m.str(p + "alignment.tokenizer.normalizer");

    // The subsampling's channels and the alignment heads' width have no key: they are the widths of one tensor each,
    // which the others are checked against.
    const int64_t channels = m.width("sub.conv.0.weight", 3), w = m.width("align.enc_proj.weight", 1);
    const int64_t k = kSubsamplingWidth, window = m.width("frontend.window", 0);
    require(window <= n_fft, m, "frontend.window is longer than cohere-transcribe.frontend.n_fft");
    int64_t sub_mels = mels;
    for (int f = factor; f > 1; f /= 2) sub_mels = (sub_mels - 1) / 2 + 1;
    const int64_t kv = (int64_t) kv_heads * head_dim, align_vocab = (int64_t) align_tokens.size();
    std::vector<TensorSpec> t = {{"frontend.window", {window}, kF32},
                                 {"frontend.filterbank", {n_fft / 2 + 1, mels}, kF32},
                                 {"sub.conv.0.weight", {k, k, 1, channels}, kF32},
                                 {"sub.conv.0.bias", {channels}, kF32},
                                 {"sub.out.weight", {channels * sub_mels, d}, kMatrix},
                                 {"sub.out.bias", {d}, kF32},
                                 {"enc.norm.weight", {d}, kF32},
                                 {"bridge.weight", {d, h}, kMatrix},
                                 {"dec.token_embd", {h, vocab}, kMatrix},
                                 {"dec.norm", {h}, kF32},
                                 {"align.ctc.weight", {d, align_vocab}, kMatrix},
                                 {"align.ctc.bias", {align_vocab}, kF32},
                                 {"align.enc_proj.weight", {d, w}, kF32},
                                 {"align.enc_proj.bias", {w}, kF32},
                                 {"align.subframes", {w, factor}, kF32},
                                 {"align.mel_proj.weight", {5, mels, w}, kF32},
                                 {"align.mel_proj.bias", {w}, kF32},
                                 {"align.out.weight", {w, 2}, kF32},
                                 {"align.out.bias", {2}, kF32}};
    int halvings = 0;
    for (int f = factor; f > 1; f /= 2) halvings++;
    for (int i = 1; i < halvings; i++) {
        add_block(t, "sub.conv." + std::to_string(i) + ".",
                  {{"dw.weight", {k, k, 1, channels}, kF32}, {"dw.bias", {channels}, kF32},
                   {"pw.weight", {channels, channels}, kMatrix}, {"pw.bias", {channels}, kF32}});
    }
    const int64_t hd = d / heads;
    add_numbered(t, "enc.blk.", layers,
                 {{"ff1_norm.weight", {d}, kF32},       {"ff1_gate.weight", {d, ffn}, kMatrix},  {"ff1_gate.bias", {ffn}, kF32},
                  {"ff1_up.weight", {d, ffn}, kMatrix}, {"ff1_up.bias", {ffn}, kF32},            {"ff1_down.weight", {ffn, d}, kMatrix},
                  {"ff1_down.bias", {d}, kF32},         {"attn_norm.weight", {d}, kF32},         {"attn_q.weight", {d, d}, kMatrix},
                  {"attn_k.weight", {d, d}, kMatrix},   {"attn_v.weight", {d, d}, kMatrix},      {"attn_q_norm.weight", {hd}, kF32},
                  {"attn_k_norm.weight", {hd}, kF32},   {"attn_out.weight", {d, d}, kMatrix},    {"attn_out.bias", {d}, kF32},
                  {"conv_norm.weight", {d}, kF32},      {"conv_pw1_a.weight", {d, d}, kMatrix},  {"conv_pw1_a.bias", {d}, kF32},
                  {"conv_pw1_gate.weight", {d, d}, kMatrix}, {"conv_pw1_gate.bias", {d}, kF32},  {"conv_dw.weight", {kernel, d}, kF32},
                  {"conv_dw.bias", {d}, kF32},          {"conv_pw2.weight", {d, d}, kMatrix},    {"conv_pw2.bias", {d}, kF32},
                  {"ff2_norm.weight", {d}, kF32},       {"ff2_gate.weight", {d, ffn}, kMatrix},  {"ff2_gate.bias", {ffn}, kF32},
                  {"ff2_up.weight", {d, ffn}, kMatrix}, {"ff2_up.bias", {ffn}, kF32},            {"ff2_down.weight", {ffn, d}, kMatrix},
                  {"ff2_down.bias", {d}, kF32}});
    add_numbered(t, "dec.blk.", dec_layers,
                 {{"attn_norm", {h}, kF32},          {"attn_q", {h, h}, kMatrix},         {"attn_k", {h, kv}, kMatrix},
                  {"attn_v", {h, kv}, kMatrix},      {"attn_q_norm", {head_dim}, kF32},   {"attn_k_norm", {head_dim}, kF32},
                  {"attn_o", {h, h}, kMatrix},       {"cross_norm", {h}, kF32},           {"cross_q", {h, h}, kMatrix},
                  {"cross_k", {h, h}, kMatrix},      {"cross_v", {h, h}, kMatrix},        {"cross_q_norm", {head_dim}, kF32},
                  {"cross_k_norm", {head_dim}, kF32}, {"cross_o", {h, h}, kMatrix},       {"ffn_norm", {h}, kF32},
                  {"ffn_gate", {h, dec_ffn}, kMatrix}, {"ffn_up", {h, dec_ffn}, kMatrix}, {"ffn_down", {dec_ffn, h}, kMatrix}});
    add_numbered(t, "align.blk.", (int) blocks,
                 {{"norm.weight", {w}, kF32}, {"norm.bias", {w}, kF32}, {"conv.weight", {align_kernel, w, w}, kF32},
                  {"conv.bias", {w}, kF32}, {"pw.weight", {w, w}, kF32}, {"pw.bias", {w}, kF32}});
    return t;
}

}  // namespace

const Layout layout = {"cohere-transcribe", 1,
                       "convert it again with reference/cohere-transcribe/convert.py, or download it again from its Hugging "
                       "Face repository",
                       tensors};

}  // namespace cohere_transcribe
