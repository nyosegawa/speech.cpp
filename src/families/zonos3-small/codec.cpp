#include "codec.h"

#include <algorithm>
#include <cmath>
#include <complex>

#include "acoustic.h"
#include "error.h"
#include "fft.h"

namespace zonos3 {
namespace {

using Tensor = ggml_tensor *;
constexpr int dims[] = {1024, 640, 384, 384, 384};
constexpr int sizes[] = {736, 2208};
constexpr int hop = 184;
constexpr int max_frames = 256;

std::string stage_name(int index) { return "zac.stage." + std::to_string(index) + "."; }

int frames(const std::vector<float> & x, int width, int limit) {
    if (x.empty() || x.size() % width || x.size() / width > (size_t) limit)
        throw Error(Fault::InvalidArgument, "invalid ZAC decoder stage input");
    return (int) (x.size() / width);
}

Tensor affine(Graph & g, const ModelFile & m, const std::string & p, Tensor x) {
    return ggml_add(g.ctx(), mul_mat(g.ctx(), m.tensor(p + ".weight"), x), m.tensor(p + ".bias"));
}

Tensor norm(Graph & g, const ModelFile & m, const std::string & p, Tensor x) {
    auto * c = g.ctx();
    return ggml_add(c, ggml_mul(c, ggml_norm(c, x, m.f32("zac.conv_eps")), m.tensor(p + ".weight")), m.tensor(p + ".bias"));
}

Tensor blocks(Graph & g, const ModelFile & m, const std::string & prefix, int count, Tensor x) {
    auto * c = g.ctx();
    const auto n = x->ne[1];
    Tensor pad = g.zeros(6, 768);
    for (int i = 0; i < count; ++i) {
        const auto p = prefix + std::to_string(i) + ".";
        Tensor rows = ggml_concat(c, pad, ggml_cont(c, ggml_transpose(c, x)), 0);
        Tensor h = ggml_ssm_conv(c, ggml_reshape_3d(c, rows, n + 6, 768, 1), m.tensor(p + "dwconv.weight"));
        h = ggml_add(c, ggml_reshape_2d(c, h, 768, n), m.tensor(p + "dwconv.bias"));
        h = ggml_gelu_erf(c, affine(g, m, p + "pwconv1", norm(g, m, p + "norm", h)));
        x = ggml_add(c, x, affine(g, m, p + "pwconv2", h));
    }
    return x;
}

// The real and imaginary parts of a Hermitian spectrum are even and odd respectively. Two real forward
// transforms give both halves of its inverse, with opposite signs for the imaginary contribution.
std::vector<float> inverse(const std::vector<float> & values, int size, int n) {
    const int bins = size / 2 + 1;
    RealFft fft(size);
    std::vector<double> real(size), imag(size), window(size), scale(n * hop);
    std::vector<std::complex<double>> a(bins), b(bins);
    std::vector<float> out(n * hop);
    for (int i = 0; i < size; ++i) window[i] = 0.5 - 0.5 * std::cos(2 * std::acos(-1.0) * i / size);
    for (int t = 0; t < n; ++t) {
        const float * row = values.data() + t * 2 * bins;
        for (int i = 0; i < bins; ++i) {
            const double mag = std::min(100.0, std::exp((double) row[i]));
            real[i] = mag * std::cos((double) row[bins + i]);
            imag[i] = mag * std::sin((double) row[bins + i]);
            if (i && i < size / 2) {
                real[size - i] = real[i];
                imag[size - i] = -imag[i];
            } else imag[i] = 0;
        }
        fft.transform(real.data(), a.data());
        fft.transform(imag.data(), b.data());
        for (int i = 0; i < size; ++i) {
            const int sample = t * hop + i - size / 2;
            if (sample < 0 || sample >= n * hop) continue;
            const int k = std::min(i, size - i);
            const double value = a[k].real() + (i <= size / 2 ? b[k].imag() : -b[k].imag());
            out[sample] += (float) (window[i] * value / size);
            scale[sample] += window[i] * window[i];
        }
    }
    for (size_t i = 0; i < out.size(); ++i) out[i] /= (float) scale[i];
    return out;
}

}  // namespace

std::vector<TensorSpec> codec_tensors(const ModelFile & m) {
    static const Storage f = float32_storage();
    for (auto key : {"zac.gain", "zac.eps", "zac.period", "zac.conv_eps"})
        if (!std::isfinite(m.f32(key)) || m.f32(key) <= 0)
            throw Error(Fault::File, m.path() + ": invalid " + key + "; " + m.remedy());
    std::vector<TensorSpec> t = {{"zac.to_external_kernel", {770, 735}, f}, {"zac.head.mixer.weight", {127, 2}, f},
        {"zac.head.norm.weight", {768}, f}, {"zac.head.norm.bias", {768}, f},
        {"zac.sem.4.weight", {768, 1024}, f}, {"zac.sem.4.bias", {1024}, f}};
    for (int i = 0; i < 10; ++i) {
        const int width = i ? 1024 : 768;
        add_block(t, "zac.vq." + std::to_string(i) + ".", {{"codebook.weight", {8, 4096}, f},
                  {"out_proj.weight", {8, width}, f}, {"out_proj.bias", {width}, f}});
    }
    for (int i = 0; i < 2; ++i) {
        add_numbered(t, i ? "zac.head.blocks." : "zac.sem.", i ? 8 : 4,
                     {{"dwconv.weight", {7, 768}, f}, {"dwconv.bias", {768}, f}, {"norm.weight", {768}, f},
                      {"norm.bias", {768}, f}, {"pwconv1.weight", {768, 2048}, f}, {"pwconv1.bias", {2048}, f},
                      {"pwconv2.weight", {2048, 768}, f}, {"pwconv2.bias", {768}, f}});
        add_block(t, "zac.head.outs." + std::to_string(i) + ".", {{"weight", {768, sizes[i] + 2}, f}, {"bias", {sizes[i] + 2}, f}});
    }
    for (int i = 0; i < 5; ++i) {
        const auto p = stage_name(i);
        const int d = i ? 768 : 1280;
        if (m.size(p + "context") > 480) throw Error(Fault::File, m.path() + ": invalid " + p + "context");
        t.push_back({p + "input_proj.weight", {dims[i], d}, f});
        if (i < 4) t.push_back({p + "output_proj.weight", {d, d}, f});
        add_numbered(t, p + "layers.", i ? 12 : 32,
                     {{"norm1.weight", {d}, f}, {"norm1.bias", {d}, f}, {"norm2.weight", {d}, f}, {"norm2.bias", {d}, f},
                      {"attention_scale", {d}, f}, {"ffn_scale", {d}, f}, {"qkv.weight", {d, 3 * d}, f},
                      {"attention_out.weight", {d, d}, f}, {"ffn.0.weight", {d, 4 * d}, f}, {"ffn.3.weight", {4 * d, d}, f}});
    }
    return t;
}

std::vector<float> Codec::latents(const std::vector<int32_t> & codes) const {
    if (codes.empty() || codes.size() % 10 || codes.size() > max_frames * 10 ||
        std::any_of(codes.begin(), codes.end(), [](int id) { return id < 0 || id >= 4096; }))
        throw Error(Fault::InvalidArgument, "give 1 to 256 frames of ten ZAC codes in [0, 4096)");
    Graph g;
    const int n = (int) codes.size() / 10;
    Tensor x = nullptr;
    for (int i = 0; i < 10; ++i) {
        const auto p = "zac.vq." + std::to_string(i) + ".";
        std::vector<int32_t> ids(n);
        for (int j = 0; j < n; ++j) ids[j] = codes[j * 10 + i];
        Tensor lookup = ggml_get_rows(g.ctx(), m_.tensor(p + "codebook.weight"), g.input(ids, n));
        Tensor next = affine(g, m_, p + "out_proj", lookup);
        x = i ? ggml_add(g.ctx(), x, next) : affine(g, m_, "zac.sem.4", blocks(g, m_, "zac.sem.", 4, next));
    }
    return evaluate(g, backend_, x);
}

std::vector<float> Codec::stage(int index, const std::vector<float> & input) const {
    if (index < 0 || index >= 5) throw Error(Fault::OutOfRange, "invalid ZAC transformer stage");
    const auto p = stage_name(index);
    const int d = dims[index], factor = index ? 2 : 1;
    const int n = frames(input, d * factor, max_frames * (1 << index) / factor);
    Graph g;
    auto * c = g.ctx();
    Tensor h = g.input(input, d * factor, n);
    if (index) h = ggml_reshape_2d(c, ggml_cont(c, ggml_permute(c, ggml_reshape_3d(c, h, 2, d, n), 1, 0, 2, 3)), d, 2 * n);
    h = mul_mat(c, m_.tensor(p + "input_proj.weight"), h);
    h = acoustic_layers(g, m_, p, h, index ? 12 : 32, m_.f32("zac.eps"), m_.f32("zac.period"), m_.size(p + "context"), 0);
    if (index < 4) h = mul_mat(c, m_.tensor(p + "output_proj.weight"), h);
    return evaluate(g, backend_, h);
}

std::vector<float> Codec::head(const std::vector<float> & input) const {
    const int n = frames(input, 768, 16 * max_frames);
    Graph g;
    return evaluate(g, backend_, blocks(g, m_, "zac.head.blocks.", 8, g.input(input, 768, n)));
}

std::vector<float> Codec::synthesize(const std::vector<float> & input) const {
    const int n = frames(input, 768, 16 * max_frames);
    if (n % 16) throw Error(Fault::InvalidArgument, "give complete ZAC frames to the inverse STFT");
    const auto kernel = Graph::read(m_.tensor("zac.head.mixer.weight"));
    const int windows = n * hop / 736;
    std::vector<float> padded((size_t) windows * 770);
    for (int i = 0; i < 2; ++i) {
        Graph g;
        Tensor h = norm(g, m_, "zac.head.norm", g.input(input, 768, n));
        const auto out = evaluate(g, backend_, affine(g, m_, "zac.head.outs." + std::to_string(i), h));
        const auto wave = inverse(out, sizes[i], n);
        for (int j = 0; j < n * hop; ++j) {
            double sum = 0;
            for (int k = std::max(0, 63 - j); k < std::min(127, n * hop + 63 - j); ++k)
                sum += (double) kernel[i * 127 + k] * wave[j + k - 63];
            padded[j + 17] += (float) sum;
        }
    }
    Graph g;
    Tensor x = g.input(padded, (int64_t) padded.size());
    Tensor w = ggml_view_2d(g.ctx(), x, 770, windows, 736 * sizeof(float), 0);
    Tensor pcm = mul_mat(g.ctx(), m_.tensor("zac.to_external_kernel"), ggml_cont(g.ctx(), w));
    return evaluate(g, backend_, ggml_scale(g.ctx(), pcm, m_.f32("zac.gain")));
}

std::vector<float> Codec::decode(const std::vector<int32_t> & codes) const {
    auto x = latents(codes);
    for (int i = 0; i < 5; ++i) x = stage(i, x);
    return synthesize(head(x));
}

bool AudioStream::emit(bool final) {
    // The transformer and convolution blocks are causal. The longer inverse STFT looks ahead by 1104
    // internal samples, the mixer by 63 and the resampler by 17. One 2944-sample frame covers all three.
    const auto pcm = codec_.decode(codes_);
    const size_t end = pcm.size() - (final ? 0 : 2940);
    if (!sink_(pcm.data() + sent_, end - sent_)) return false;
    sent_ = end;
    return true;
}

bool AudioStream::push(const Codes & frame) {
    codes_.insert(codes_.end(), frame.begin(), frame.end());
    if (codes_.size() != next_ * 10) return true;
    next_ *= 2;
    return emit(false);
}

bool AudioStream::end() {
    return emit(true);
}

}  // namespace zonos3
