#include "input.h"

#include <algorithm>
#include <cmath>

#include "error.h"
#include "acoustic.h"

namespace zonos3 {
namespace {

using Tensor = ggml_tensor *;
constexpr int width[] = {512, 768, 768, 768, 768, 1280};
constexpr int in[] = {92, 768, 768, 768, 768, 1280};
constexpr int out[] = {384, 384, 384, 384, 640, 1024};
constexpr int stages = 6;
constexpr int ref_layers = 16;
constexpr int wave_layers = 2;
constexpr int frame = 2940;
constexpr int taps = 769;
constexpr int stride = 735;
constexpr int phases = 736;

std::string prefix(int i) { return "wave." + std::to_string(i) + "."; }

}  // namespace

std::vector<TensorSpec> input_tensors(const ModelFile & m) {
    static const Storage f = float32_storage();
    auto require = [&](bool valid, const std::string & key) {
        if (!valid) throw Error(Fault::File, m.path() + ": invalid ZONOS3-Small " + key + "; " + m.remedy());
    };
    require(m.size("ref.width") == 8 && m.size("ref.tts") <= 8 && m.size("ref.asr") <= 8, "frame grouping");
    for (auto name : {"wave.eps", "ref.eps", "wave.period", "ref.period"}) {
        require(std::isfinite(m.f32(name)) && m.f32(name) > 0, name);
    }
    std::vector<TensorSpec> t = {{"wave.sinc", {taps, phases}, f}};
    for (int i = 0; i < stages; ++i) {
        const auto p = prefix(i);
        const int d = width[i];
        require(m.size(p + "context") <= 512 && m.u32(p + "lookahead") <= 32, p + "window");
        if (i != 1) t.push_back({p + "input_proj.weight", {in[i], d}, f});
        t.push_back({p + "output_proj.weight", {d, out[i]}, f});
        for (int j = 0; j < wave_layers; ++j) {
            const auto b = p + "layers." + std::to_string(j) + ".";
            for (auto key : {"norm1.weight", "norm1.bias", "norm2.weight", "norm2.bias", "attention_scale", "ffn_scale"})
                t.push_back({b + key, {d}, f});
            add_block(t, b, {{"qkv.weight", {d, 3 * d}, f}, {"attention_out.weight", {d, d}, f},
                             {"ffn.0.weight", {d, 4 * d}, f}, {"ffn.3.weight", {4 * d, d}, f}});
        }
    }
    const int d = 1024, r = 2560, ff = 2816;
    add_block(t, "ref.", {{"proj.weight", {8 * d, r}, f}, {"proj.bias", {r}, f}, {"enc.in_norm.weight", {d}, f},
                           {"enc.w_in.weight", {d, d}, f}, {"enc.out_norm.weight", {d}, f}, {"enc.proj1.weight", {8 * d, r}, f},
                           {"enc.proj2.weight", {r, r}, f}});
    for (int i = 0; i < ref_layers; ++i) {
        add_block(t, "ref.enc.layers." + std::to_string(i) + ".",
                  {{"attention_norm.weight", {d}, f}, {"ffn_norm.weight", {d}, f}, {"temp", {1, 8}, f},
                   {"w13.weight", {d, 2 * ff}, f}, {"w2.weight", {ff, d}, f}, {"wo.weight", {d, d}, f}, {"wqkv.weight", {d, 3 * d}, f}});
    }
    return t;
}

Input::Input(const ModelFile & m, ggml_backend_t backend) : m_(m), backend_(backend) {}

std::vector<float> Input::patches(const std::vector<float> & pcm) const {
    if (pcm.empty() || pcm.size() > 300 * 44100 || !std::all_of(pcm.begin(), pcm.end(), [](float v) { return std::isfinite(v); }))
        throw Error(Fault::OutOfRange, "give ZONOS3-Small a finite audio clip of more than zero and at most 300 seconds", "audio");
    // A 2940-sample frame spans exactly four periods of the 44100 to 44160 Hz sinc kernel. The official
    // encoder discards one full leading frame, so its first retained window starts at the left filter halo.
    const size_t windows = (pcm.size() + frame - 1) / frame * (frame / stride);
    const int halo = (taps - stride) / 2;
    std::vector<float> padded(windows * taps);
    std::copy(pcm.begin(), pcm.end(), padded.begin() + halo);
    Graph g;
    Tensor x = g.input(padded, (int64_t) padded.size());
    Tensor w = ggml_view_2d(g.ctx(), x, taps, windows, stride * sizeof(float), 0);
    return evaluate(g, backend_, mul_mat(g.ctx(), m_.tensor("wave.sinc"), ggml_cont(g.ctx(), w)));
}

std::vector<float> Input::stage(int i, const std::vector<float> & tokens) const {
    if (i < 0 || i >= stages || tokens.empty() || tokens.size() % in[i] || tokens.size() / in[i] > 300 * 480)
        throw Error(Fault::InvalidArgument, "invalid ZONOS3-Small wave stage or token count");
    const int n = (int) (tokens.size() / in[i]), merge = i == stages - 1 ? 1 : 2;
    if (n % merge) throw Error(Fault::InvalidArgument, "incomplete pair of ZONOS3-Small wave tokens");
    const auto p = prefix(i);
    const int history = m_.size(p + "context"), ahead = (int) m_.u32(p + "lookahead");
    const float eps = m_.f32("wave.eps"), period = m_.f32("wave.period");
    std::vector<float> output;
    output.reserve((size_t) n * out[i]);
    // Both layers see beyond a block boundary. Carry their combined receptive field, then keep only
    // the middle rows, whose attention sees exactly the same keys as it would for the full clip.
    constexpr int block = 2048;
    for (int start = 0; start < n; start += block) {
        const int count = std::min(block, n - start);
        const int first = std::max(0, start - wave_layers * (history - 1));
        const int last = std::min(n, start + count + wave_layers * ahead);
        Graph g;
        auto * c = g.ctx();
        Tensor h = g.input(std::vector<float>(tokens.begin() + first * in[i], tokens.begin() + last * in[i]), in[i], last - first);
        if (i != 1) h = mul_mat(c, m_.tensor(p + "input_proj.weight"), h);
        h = acoustic_layers(g, m_, p, h, wave_layers, eps, period, history, ahead);
        Tensor y = mul_mat(c, m_.tensor(p + "output_proj.weight"), ggml_view_2d(c, h, width[i], count, h->nb[1], (start - first) * h->nb[1]));
        if (merge == 2) {
            // The two time steps of a pair are adjacent within each channel of the next stage.
            y = ggml_cont(c, ggml_permute(c, ggml_reshape_3d(c, y, out[i], merge, count / merge), 1, 0, 2, 3));
        }
        const auto part = evaluate(g, backend_, y);
        output.insert(output.end(), part.begin(), part.end());
    }
    return output;
}

std::vector<float> Input::encode(const std::vector<float> & audio) const {
    auto x = patches(audio);
    for (int i = 0; i < stages; ++i) x = stage(i, x);
    return x;
}

std::vector<float> Input::compress(Use use, const std::vector<float> & latents) const {
    const int d = 1024, ff = 2816;
    const int seconds = use == Use::Voice ? 240 : 300;
    if (latents.empty() || latents.size() % d || latents.size() / d > (size_t) seconds * 15 ||
        !std::all_of(latents.begin(), latents.end(), [](float v) { return std::isfinite(v); }))
        throw Error(Fault::OutOfRange, "invalid ZONOS3-Small wave latents for a clip of up to " + std::to_string(seconds) + " seconds", "audio");
    const int n = (int) (latents.size() / d), slots = m_.size("ref.width"), step = m_.size(use == Use::Voice ? "ref.tts" : "ref.asr");
    const int rows = (n + step - 1) / step;
    std::vector<int32_t> indices(rows * slots, n);
    for (int i = 0; i < n; ++i) indices[(i / step) * slots + i % step] = i;
    std::vector<float> rounded(latents.size());
    std::transform(latents.begin(), latents.end(), rounded.begin(), [](float x) { return ggml_bf16_to_fp32(ggml_fp32_to_bf16(x)); });
    Graph g;
    auto * c = g.ctx();
    const float eps = m_.f32("ref.eps"), period = m_.f32("ref.period");
    Tensor ids = g.input(indices, (int64_t) indices.size());
    auto group = [&](Tensor x) {
        Tensor padded = ggml_concat(c, x, g.zeros(d, 1), 1);
        return ggml_reshape_2d(c, ggml_get_rows(c, padded, ids), d * slots, rows);
    };
    auto norm = [&](Tensor x, const std::string & name) { return ggml_mul(c, ggml_rms_norm(c, x, eps), m_.tensor(name + ".weight")); };
    Tensor x = g.input(rounded, d, n);
    Tensor residual = ggml_add(c, mul_mat(c, m_.tensor("ref.proj.weight"), group(x)), m_.tensor("ref.proj.bias"));
    Tensor h = mul_mat(c, m_.tensor("ref.enc.w_in.weight"), norm(x, "ref.enc.in_norm"));
    for (int i = 0; i < ref_layers; ++i) {
        const auto p = "ref.enc.layers." + std::to_string(i) + ".";
        Tensor qkv = mul_mat(c, m_.tensor(p + "wqkv.weight"), norm(h, p + "attention_norm"));
        Tensor a = attention(g, qkv, 128, period, n, n, ggml_abs(c, m_.tensor(p + "temp")));
        h = ggml_add(c, h, mul_mat(c, m_.tensor(p + "wo.weight"), a));
        Tensor pair = mul_mat(c, m_.tensor(p + "w13.weight"), norm(h, p + "ffn_norm"));
        Tensor up = ggml_view_2d(c, pair, ff, n, pair->nb[1], 0);
        Tensor gate = ggml_view_2d(c, pair, ff, n, pair->nb[1], ff * sizeof(float));
        Tensor f = ggml_mul(c, ggml_cont(c, up), ggml_silu(c, ggml_cont(c, gate)));
        h = ggml_add(c, h, mul_mat(c, m_.tensor(p + "w2.weight"), f));
    }
    Tensor groups = group(norm(h, "ref.enc.out_norm"));
    Tensor hidden = ggml_gelu_erf(c, mul_mat(c, m_.tensor("ref.enc.proj1.weight"), groups));
    return evaluate(g, backend_, ggml_add(c, residual, mul_mat(c, m_.tensor("ref.enc.proj2.weight"), hidden)));
}

}  // namespace zonos3
