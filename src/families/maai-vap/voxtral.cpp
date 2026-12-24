#include "encoder.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "error.h"
#include "fft.h"
#include "graph.h"
#include "keys-values.h"

namespace maai_vap {

namespace {

using Tensor = ggml_tensor *;
const std::string key = "maai-vap.voxtral.";
const Storage f32 = float32_storage();
const Storage matrix = quantized_storage({{GGML_TYPE_F32, "0.20.1"}, {GGML_TYPE_F16, "0.20.1"}});

void require(const ModelFile & m, bool ok, const std::string & what) {
    if (!ok) throw Error(Fault::File, m.path() + ": invalid " + what + "; " + m.remedy());
}

struct Stack {
    bool decoder;
    int layers, width, ffn, head, heads, kv, window, steps;
    float eps, theta;
    std::string prefix;

    Stack(const ModelFile & m, bool text) : decoder(text), steps(text ? 1 : 4), prefix(text ? "vox.dec." : "vox.enc.") {
        const std::string p = key + (text ? "dec." : "enc.");
        layers = m.size(p + "num_hidden_layers");
        width = m.size(p + "hidden_size");
        ffn = m.size(p + "intermediate_size");
        head = m.size(p + "head_dim");
        heads = m.size(p + "num_attention_heads");
        kv = m.size(p + "num_key_value_heads");
        window = m.size(p + "sliding_window");
        eps = m.f32(p + "rms_norm_eps");
        theta = m.f32(p + "rope_theta");
        require(m, layers <= 32 && width <= 3072 && width % 2 == 0 && ffn <= 9216 && head <= 128 && head % 2 == 0 &&
                       heads <= 32 && heads % kv == 0 && window <= 8192 && (int64_t) head * kv * window <= 1024 * 8192 &&
                       std::isfinite(eps) && eps > 0 && std::isfinite(theta) && theta > 0,
                p + "dimensions, normalization or rotation");
    }

    void tensors(std::vector<TensorSpec> & t, int rank) const {
        for (int i = 0; i < layers; ++i) {
            const std::string p = prefix + std::to_string(i) + ".";
            add_block(t, p, {
                {"attn_norm", {width}, f32}, {"ffn_norm", {width}, f32},
                {"gate.weight", {width, ffn}, matrix}, {"up.weight", {width, ffn}, matrix}, {"down.weight", {ffn, width}, matrix},
            });
            for (const std::string name : {"q", "k", "v", "o"}) {
                const int in = name == "o" ? head * heads : width;
                const int out = name == "o" ? width : head * (name == "q" ? heads : kv);
                t.push_back({p + name + ".weight", {in, out}, matrix});
                if (decoder) {
                    t.push_back({p + name + ".lora_a.weight", {in, rank}, f32});
                    t.push_back({p + name + ".lora_b.weight", {rank, out}, f32});
                } else if (name != "k") {
                    t.push_back({p + name + ".bias", {out}, f32});
                }
            }
            if (decoder) {
                t.push_back({p + "ada1", {width, 32}, f32});
                t.push_back({p + "ada2", {32, width}, f32});
            } else {
                t.push_back({p + "down.bias", {width}, f32});
            }
        }
    }
};

struct Config {
    Stack enc, dec;
    int bins, fft, hop, delay, rank, left;
    float scale, log_max;

    explicit Config(const ModelFile & m)
        : enc(m, false), dec(m, true), bins(m.size(key + "mel_bins")), fft(m.size(key + "n_fft")), hop(m.size(key + "hop_length")),
          delay(m.size("maai-vap.input_delay_samples")), rank(m.size(key + "lora_r")),
          left(m.size(key + "n_left")), scale(m.f32(key + "lora_scale")),
          log_max(m.f32(key + "log_max")) {
        require(m, fft == 400 && hop == 160 && bins == 128 && delay >= fft / 2 - hop && delay <= 1280 &&
                       std::isfinite(log_max), key + "spectrogram settings");
        require(m, rank <= 64 && std::isfinite(scale) && scale > 0 && left <= 32 && 4 * left <= enc.window && left <= dec.window, key + "teacher settings");
    }
};

// The audio stack processes four queries at once. Its first query still needs three rows that the last
// query no longer sees. Rounding the capacity up to a multiple of four keeps each write contiguous.
class Window {
public:
    Window(const Stack & s, ggml_backend_t backend)
        : s_(s), rows_((s.window + 2 * s.steps - 2) / s.steps * s.steps),
          ctx_(ggml_init({ggml_tensor_overhead() * 2 * (size_t) s.layers, nullptr, true}), ggml_free),
          buffer_(nullptr, ggml_backend_buffer_free) {
        if (!ctx_) throw Error(Fault::OutOfMemory, "cannot create the Voxtral attention context");
        for (int l = 0; l < s.layers; ++l) {
            keys_.push_back(ggml_new_tensor_4d(ctx_.get(), GGML_TYPE_F32, s.head, rows_, s.kv, 2));
            values_.push_back(ggml_new_tensor_4d(ctx_.get(), GGML_TYPE_F32, rows_, s.head, s.kv, 2));
        }
        buffer_.reset(ggml_backend_alloc_ctx_tensors(ctx_.get(), backend));
        if (!buffer_) throw Error(Fault::OutOfMemory, "cannot allocate the Voxtral attention cache");
    }

    void begin(Graph & g, int first, int n) {
        offset_ = first % rows_;
        count_ = std::min(rows_, first + n);
        mask_ = nullptr;
        if (n == 1) return;
        std::vector<float> mask((size_t) count_ * n);
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < count_; ++j) {
                const int age = (offset_ + n - 1 - j + rows_) % rows_ - (n - 1 - i);
                if (age < 0 || age >= s_.window) mask[(size_t) i * count_ + j] = -INFINITY;
            }
        }
        mask_ = g.input(mask, count_, n);
    }

    Tensor attend(Graph & g, int layer, Tensor q, Tensor k, Tensor v) const {
        ggml_context * c = g.ctx();
        const int d = s_.head, h = s_.kv, n = (int) q->ne[2];
        Tensor kc = keys_[layer], vc = values_[layer];
        const auto keys = [&](int offset, int len) {
            return ggml_view_4d(c, kc, d, len, h, 2, kc->nb[1], kc->nb[2], kc->nb[3], offset * kc->nb[1]);
        };
        const auto values = [&](int offset, int len) {
            return ggml_view_4d(c, vc, len, d, h, 2, vc->nb[1], vc->nb[2], vc->nb[3], offset * vc->nb[0]);
        };
        g.copy(ggml_permute(c, k, 0, 2, 1, 3), keys(offset_, n));
        g.copy(ggml_permute(c, v, 1, 2, 0, 3), values(offset_, n));
        Tensor scores = mul_mat(c, keys(0, count_), ggml_cont(c, ggml_permute(c, q, 0, 2, 1, 3)));
        scores = ggml_soft_max_ext(c, scores, mask_, 1.0f / std::sqrt((float) d), 0.0f);
        Tensor out = mul_mat(c, values(0, count_), scores);
        return ggml_reshape_2d(c, ggml_cont(c, ggml_permute(c, out, 0, 2, 1, 3)), d * s_.heads, n * 2);
    }

private:
    Stack s_;
    int rows_, offset_ = 0, count_ = 0;
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx_;
    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer_;
    std::vector<Tensor> keys_, values_;
    Tensor mask_ = nullptr;
};

class Voxtral final : public Encoder {
public:
    Voxtral(const ModelFile & m, ggml_backend_t backend)
        : m_(m), b_(backend), cfg_(m), encoder_(cfg_.enc, b_), decoder_(cfg_.dec, b_), fft_(cfg_.fft),
          filters_(Graph::read(m.tensor("vox.mel"))), window_(Graph::read(m.tensor("vox.window"))),
          samples_(2, std::vector<float>(1280 + cfg_.fft / 2 + cfg_.delay)),
          pad1_(2 * 2 * cfg_.bins), pad2_(2 * cfg_.enc.width),
          alloc_(ggml_gallocr_new(ggml_backend_get_default_buffer_type(b_)), ggml_gallocr_free) {
        if (!alloc_) throw Error(Fault::OutOfMemory, "cannot allocate the Voxtral graph");
    }

    std::vector<float> step(const float * a, const float * b) override;

private:
    const ModelFile & m_;
    ggml_backend_t b_;
    Config cfg_;
    Window encoder_, decoder_;
    RealFft fft_;
    std::vector<float> filters_, window_;
    std::vector<std::vector<float>> samples_;
    std::vector<float> pad1_, pad2_;
    std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)> alloc_;
    int position_ = 0;
    std::vector<float> prefix_;

    std::vector<float> advance(const float * a, const float * b, int count);

    std::vector<float> mel(const float * a, const float * b);
    Tensor stack(Graph & graph, const Stack & s, Window & cache, Tensor x, Tensor & mix);
};

std::vector<float> Voxtral::mel(const float * a, const float * b) {
    const int bins = cfg_.bins, frequencies = cfg_.fft / 2 + 1;
    std::vector<double> frame(cfg_.fft);
    std::vector<std::complex<double>> spectrum(frequencies);
    std::vector<float> power(frequencies), input(2 * 10 * bins);
    for (int channel = 0; channel < 2; ++channel) {
        auto & x = samples_[channel];
        const float * audio = channel == 0 ? a : b;
        std::copy_n(audio, 1280, x.end() - 1280);
        float * out = input.data() + channel * 10 * bins;
        std::copy_n(pad1_.data() + channel * 2 * bins, 2 * bins, out);
        for (int i = 0; i < 8; ++i) {
            for (int j = 0; j < cfg_.fft; ++j) frame[j] = x[i * cfg_.hop + j] * window_[j];
            fft_.transform(frame.data(), spectrum.data());
            for (int j = 0; j < frequencies; ++j) power[j] = (float) std::norm(spectrum[j]);
            for (int j = 0; j < bins; ++j) {
                float sum = 0;
                for (int k = 0; k < frequencies; ++k) sum += filters_[j * frequencies + k] * power[k];
                out[(2 + i) * bins + j] = (std::max(std::log10(std::max(1e-10f, sum)), cfg_.log_max - 8.0f) + 4.0f) / 4.0f;
            }
        }
        std::copy_n(out + 8 * bins, 2 * bins, pad1_.data() + channel * 2 * bins);
        std::copy(x.begin() + 1280, x.end(), x.begin());
    }
    return input;
}

Tensor Voxtral::stack(Graph & g, const Stack & s, Window & cache, Tensor x, Tensor & mix) {
    ggml_context * c = g.ctx();
    const int first = position_ * s.steps;
    const int n = (int) x->ne[1] / 2;
    cache.begin(g, first, n);
    Tensor pos = positions(g, first, n);
    Tensor weights = ggml_soft_max(c, m_.tensor(s.decoder ? "vox.dec_logits" : "vox.enc_logits"));
    for (int i = 0; i < s.layers; ++i) {
        const std::string p = s.prefix + std::to_string(i) + ".";
        const auto w = [&](const std::string & name) { return m_.tensor(p + name); };
        const auto project = [&](Tensor a, const std::string & name) {
            Tensor y = mul_mat(c, w(name + ".weight"), a);
            if (s.decoder) {
                Tensor delta = mul_mat(c, w(name + ".lora_b.weight"), mul_mat(c, w(name + ".lora_a.weight"), a));
                return ggml_add(c, y, ggml_scale(c, delta, cfg_.scale));
            }
            return name == "k" ? y : ggml_add(c, y, w(name + ".bias"));
        };
        const auto rope = [&](Tensor a) {
            return ggml_rope_ext(c, a, pos, nullptr, s.head, GGML_ROPE_TYPE_NEOX, 0, s.theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        };
        Tensor h = ggml_mul(c, ggml_rms_norm(c, x, s.eps), w("attn_norm"));
        Tensor q = rope(ggml_reshape_4d(c, project(h, "q"), s.head, s.heads, n, 2));
        Tensor k = rope(ggml_reshape_4d(c, project(h, "k"), s.head, s.kv, n, 2));
        Tensor v = ggml_reshape_4d(c, project(h, "v"), s.head, s.kv, n, 2);
        x = ggml_add(c, x, project(cache.attend(g, i, q, k, v), "o"));
        h = ggml_mul(c, ggml_rms_norm(c, x, s.eps), w("ffn_norm"));
        if (s.decoder) {
            Tensor t = ggml_gelu_erf(c, mul_mat(c, w("ada1"), m_.tensor("vox.time")));
            h = ggml_mul(c, h, ggml_scale_bias(c, mul_mat(c, w("ada2"), t), 1.0f, 1.0f));
        }
        Tensor act = ggml_mul(c, ggml_silu(c, mul_mat(c, w("gate.weight"), h)), mul_mat(c, w("up.weight"), h));
        Tensor down = s.decoder ? mul_mat_f32_activations(c, w("down.weight"), act)
                                : ggml_add(c, mul_mat(c, w("down.weight"), act), w("down.bias"));
        x = ggml_add(c, x, down);
        // The teacher's hooks mix residuals before either stack's final RMSNorm.
        Tensor weighted = ggml_mul(c, ggml_norm(c, x, 1e-5f), ggml_view_1d(c, weights, 1, i * weights->nb[0]));
        mix = i == 0 ? weighted : ggml_add(c, mix, weighted);
        g.expand(mix);
    }
    return x;
}

std::vector<float> Voxtral::step(const float * a, const float * b) {
    if (position_ < cfg_.left) {
        // The teacher sends the same leading silence through both Voxtral and the turn predictor.
        // Running the prefix together reads the 4B parameters once before the first real sample.
        for (int i = 0; i < 1280; ++i) {
            if (a[i] != 0 || b[i] != 0) throw std::logic_error("Voxtral needs its silent prefix before the conversation");
        }
        if (position_ == 0) prefix_ = advance(a, b, cfg_.left);
        const size_t dim = prefix_.size() / (2 * cfg_.left);
        std::vector<float> out(2 * dim);
        for (int i = 0; i < 2; ++i) {
            std::copy_n(prefix_.data() + (i * cfg_.left + position_) * dim, dim, out.data() + i * dim);
        }
        ++position_;
        return out;
    }
    if (position_ >= std::numeric_limits<int>::max() / cfg_.enc.steps)
        throw Error(Fault::OutOfRange, "Voxtral position exceeds the 32-bit rotary indices; start another session");
    std::vector<float> out = advance(a, b, 1);
    ++position_;
    return out;
}

std::vector<float> Voxtral::advance(const float * a, const float * b, int count) {
    Graph g(8192);
    ggml_context * c = g.ctx();
    const int width = cfg_.enc.width, frames = 8 * count;
    const auto conv = [&](Tensor x, int stride, const std::string & name) {
        const int64_t rows = frames / stride, cols = 3 * x->ne[0];
        const auto tap = [&](int i) {
            return ggml_view_3d(c, x, x->ne[0], rows, 2, x->nb[1] * stride, x->nb[2], i * x->nb[1]);
        };
        Tensor patches = ggml_concat(c, ggml_concat(c, tap(0), tap(1), 0), tap(2), 0);
        Tensor y = mul_mat(c, m_.tensor(name + ".weight"), ggml_reshape_2d(c, patches, cols, rows * 2));
        return ggml_gelu_erf(c, ggml_add(c, y, m_.tensor(name + ".bias")));
    };
    std::vector<float> input = mel(a, b);
    if (count > 1) {
        const float silence = input[2 * cfg_.bins];
        input.assign(2 * (frames + 2) * cfg_.bins, silence);
        for (int i = 0; i < 2; ++i) std::fill_n(input.data() + i * (frames + 2) * cfg_.bins, 2 * cfg_.bins, 0.0f);
    }
    Tensor embedded = ggml_reshape_3d(c, conv(g.input(input, cfg_.bins, frames + 2, 2), 1, "vox.conv1"), width, frames, 2);
    Tensor pad = ggml_cont(c, ggml_view_2d(c, embedded, width, 2, embedded->nb[2], (frames - 1) * embedded->nb[1]));
    g.output(pad);
    Tensor x = conv(ggml_concat(c, g.input(pad2_, width, 1, 2), embedded, 1), 2, "vox.conv2");
    Tensor enc = nullptr, dec = nullptr;
    x = stack(g, cfg_.enc, encoder_, x, enc);
    x = ggml_mul(c, ggml_rms_norm(c, x, cfg_.enc.eps), m_.tensor("vox.norm"));
    x = ggml_gelu_erf(c, mul_mat(c, m_.tensor("vox.proj1"), ggml_reshape_2d(c, x, width * 4, 2 * count)));
    Tensor token = m_.tensor(position_ == 0 ? "vox.bos" : "vox.pad");
    if (count > 1) {
        Tensor pads = ggml_repeat_4d(c, m_.tensor("vox.pad"), cfg_.dec.width, count - 1, 1, 1);
        token = ggml_concat(c, token, pads, 1);
    }
    x = ggml_add(c, mul_mat(c, m_.tensor("vox.proj2"), x), token);
    stack(g, cfg_.dec, decoder_, x, dec);
    const auto post = [&](Tensor features, const std::string & name) {
        return ggml_add(c, mul_mat(c, m_.tensor(name + ".weight"), ggml_norm(c, features, 1e-5f)), m_.tensor(name + ".bias"));
    };
    Tensor output = ggml_add(c, post(ggml_reshape_2d(c, enc, width * 4, 2 * count), "vox.post_enc"), post(dec, "vox.post_dec"));
    g.output(output);
    g.compute(b_, alloc_.get());
    Graph::read(pad, pad2_);
    return Graph::read(output);
}

}  // namespace

void voxtral_tensors(const ModelFile & m, std::vector<TensorSpec> & t) {
    const Config cfg(m);
    const int en = cfg.enc.width, de = cfg.dec.width, dim = m.size("maai-vap.dim");
    add_block(t, "vox.", {
        {"mel", {cfg.fft / 2 + 1, cfg.bins}, f32}, {"window", {cfg.fft}, f32},
        {"conv1.weight", {3 * cfg.bins, en}, matrix}, {"conv1.bias", {en}, f32},
        {"conv2.weight", {3 * en, en}, matrix}, {"conv2.bias", {en}, f32},
        {"norm", {en}, f32}, {"proj1", {4 * en, de}, matrix}, {"proj2", {de, de}, matrix},
        {"bos", {de}, f32}, {"pad", {de}, f32}, {"time", {de}, f32},
        {"enc_logits", {cfg.enc.layers}, f32}, {"dec_logits", {cfg.dec.layers}, f32},
        {"post_enc.weight", {4 * en, dim}, matrix}, {"post_enc.bias", {dim}, f32},
        {"post_dec.weight", {de, dim}, matrix}, {"post_dec.bias", {dim}, f32},
    });
    cfg.enc.tensors(t, cfg.rank);
    cfg.dec.tensors(t, cfg.rank);
}

std::unique_ptr<Encoder> make_voxtral(const ModelFile & m, ggml_backend_t backend) {
    return std::make_unique<Voxtral>(m, backend);
}

}  // namespace maai_vap
