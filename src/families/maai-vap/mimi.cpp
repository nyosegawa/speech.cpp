#include "encoder.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>

#include "error.h"
#include "graph.h"

namespace maai_vap {

namespace {

constexpr int kSamples = 1280;
constexpr int kHalfWidth = 7;

struct ShapeOfMimi {
    int filters, dim, heads, layers, ff, window, delay;
    float eps, theta;
    std::vector<int32_t> strides;

    explicit ShapeOfMimi(const ModelFile & m)
        : filters(m.size("maai-vap.mimi.num_filters")), dim(m.size("maai-vap.mimi.hidden_size")),
          heads(m.size("maai-vap.mimi.num_attention_heads")), layers(m.size("maai-vap.mimi.num_hidden_layers")),
          ff(m.size("maai-vap.mimi.intermediate_size")), window(m.size("maai-vap.mimi.sliding_window")),
          delay(m.size("maai-vap.input_delay_samples")), eps(m.f32("maai-vap.mimi.norm_eps")),
          theta(m.f32("maai-vap.mimi.rope_theta")), strides(m.i32_array("maai-vap.mimi.strides")) {
        auto require = [&](bool condition, const std::string & what) {
            if (!condition) throw Error(Fault::File, m.path() + ": invalid " + what + "; " + m.remedy());
        };
        require(delay >= kHalfWidth && delay <= kSamples, "maai-vap.input_delay_samples");
        require(filters == 64 && strides == std::vector<int32_t>{4, 5, 6, 8}, "Mimi convolution dimensions");
        require(dim == 512 && heads == 8 && layers == 8 && ff == 2048 && window == 250, "Mimi transformer dimensions");
        require(std::isfinite(eps) && eps > 0 && std::isfinite(theta) && theta > 0, "Mimi norm_eps or rope_theta");
    }

    /** Calls f for the SEANet convolutions in time order, including the two in each residual block. */
    template <class F>
    void convolutions(F f) const {
        f("mimi.conv.0", 1, filters, 7, 1);
        int n = filters, index = 1;
        for (int stride : strides) {
            const std::string block = "mimi.conv." + std::to_string(index) + ".block.";
            f(block + "1", n, n / 2, 3, 1);
            f(block + "3", n / 2, n, 1, 1);
            f("mimi.conv." + std::to_string(index + 2), n, n * 2, stride * 2, stride);
            index += 3;
            n *= 2;
        }
        f("mimi.conv." + std::to_string(index + 1), n, dim, 3, 1);
    }
};

class Mimi final : public Encoder {
public:
    Mimi(const ModelFile & m, ggml_backend_t backend)
        : m_(m), backend_(backend), s_(m), audio_(2 * (s_.delay + kHalfWidth + kSamples)),
          ctx_(ggml_init({ggml_tensor_overhead() * (2 * s_.layers + 2 + 3 * s_.strides.size()), nullptr, true}), ggml_free),
          allocator_(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend)), ggml_gallocr_free) {
        if (!ctx_ || !allocator_) throw Error(Fault::OutOfMemory, "cannot allocate the Mimi encoder context");
        s_.convolutions([&](const std::string & name, int in, int, int width, int stride) {
            auto * history = width == stride ? nullptr : ggml_new_tensor_3d(ctx_.get(), GGML_TYPE_F32, in, width - stride, 2);
            convolutions_.push_back({m_.tensor(name + ".weight"), m_.tensor(name + ".bias"), stride, history});
        });
        // Each call writes two frames. Two extra slots keep writes contiguous across wraparound and
        // leave the oldest key the first frame still needs intact while writing the second.
        const int d = s_.dim / s_.heads;
        for (int i = 0; i < s_.layers; ++i) {
            keys_.push_back(ggml_new_tensor_4d(ctx_.get(), GGML_TYPE_F32, d, capacity(), s_.heads, 2));
            values_.push_back(ggml_new_tensor_4d(ctx_.get(), GGML_TYPE_F32, capacity(), d, s_.heads, 2));
        }
        buffer_.reset(ggml_backend_alloc_ctx_tensors(ctx_.get(), backend));
        if (!buffer_) throw Error(Fault::OutOfMemory, "cannot allocate the Mimi encoder state");
        ggml_backend_buffer_clear(buffer_.get(), 0);
    }

    std::vector<float> step(const float * a, const float * b) override;

private:
    struct Conv {
        ggml_tensor * weight;
        ggml_tensor * bias;
        int stride;
        ggml_tensor * history;

        ggml_tensor * apply(Graph & g, ggml_tensor * x) const;
    };

    int capacity() const { return s_.window + 2; }
    ggml_tensor * encode(Graph & g, ggml_tensor * input) const;
    ggml_tensor * block(Graph & g, ggml_tensor * x, int i, ggml_tensor * pos, ggml_tensor * mask) const;

    const ModelFile & m_;
    ggml_backend_t backend_;
    ShapeOfMimi s_;
    std::vector<float> audio_;
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx_;
    std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)> allocator_;
    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer_{nullptr, ggml_backend_buffer_free};
    std::vector<Conv> convolutions_;
    std::vector<ggml_tensor *> keys_, values_;
    int position_ = 0;
};

ggml_tensor * Mimi::Conv::apply(Graph & g, ggml_tensor * x) const {
    ggml_context * c = g.ctx();
    if (history) {
        x = ggml_concat(c, history, x, 1);
        g.copy(ggml_view_3d(c, x, x->ne[0], history->ne[1], 2, x->nb[1], x->nb[2],
                            (x->ne[1] - history->ne[1]) * x->nb[1]), history);
    }
    if (weight->ne[0] > 1) {
        auto * time_first = ggml_cont(c, ggml_permute(c, x, 1, 0, 2, 3));
        x = ggml_im2col(c, weight, time_first, stride, 0, 0, 0, 1, 0, false, GGML_TYPE_F32);
    }
    // Rounding the resampler and convolution inputs to half precision on Metal reduces projection SNR
    // from 88.7 dB to 36.5 dB over the first 21.6 s of MaAI's Japanese example (medium MC Kyoto, 2026-12-24).
    auto * w = ggml_reshape_2d(c, weight, weight->ne[0] * weight->ne[1], weight->ne[2]);
    return ggml_add(c, mul_mat_f32_activations(c, w, x), bias);
}

ggml_tensor * Mimi::encode(Graph & g, ggml_tensor * input) const {
    ggml_context * c = g.ctx();
    // The resampler takes a window of 16 input samples every two samples and gives three phases in time order.
    auto * kernel = m_.tensor("mimi.resample");
    auto * windows = ggml_im2col(c, ggml_reshape_3d(c, kernel, 16, 1, 3), input, 2, 0, 0, 0, 1, 0, false, GGML_TYPE_F32);
    auto * x = ggml_reshape_3d(c, mul_mat_f32_activations(c, kernel, windows), 1, kSamples * 3 / 2, 2);
    auto conv = convolutions_.begin();
    x = (conv++)->apply(g, x);
    for (size_t i = 0; i < s_.strides.size(); ++i) {
        auto * h = (conv++)->apply(g, ggml_elu(c, x));
        h = (conv++)->apply(g, ggml_elu(c, h));
        x = (conv++)->apply(g, ggml_elu(c, ggml_add(c, x, h)));
    }
    return conv->apply(g, ggml_elu(c, x));
}

ggml_tensor * Mimi::block(Graph & g, ggml_tensor * x, int i, ggml_tensor * pos, ggml_tensor * mask) const {
    ggml_context * c = g.ctx();
    const std::string prefix = "mimi.blk." + std::to_string(i) + ".";
    const auto tensor = [&](const std::string & key) { return m_.tensor(prefix + key); };
    const auto norm = [&](ggml_tensor * input, const std::string & name) {
        return ggml_add(c, ggml_mul(c, ggml_norm(c, input, s_.eps), tensor(name + ".weight")), tensor(name + ".bias"));
    };
    const int d = s_.dim / s_.heads;
    ggml_tensor * z = norm(x, "input_layernorm");
    const auto project = [&](const std::string & name) {
        return ggml_reshape_4d(c, mul_mat(c, tensor("self_attn." + name + "_proj.weight"), z), d, s_.heads, 2, 2);
    };
    const auto rotate = [&](ggml_tensor * t) {
        return ggml_rope_ext(c, t, pos, nullptr, d, GGML_ROPE_TYPE_NEOX, 0, s_.theta, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    };
    auto * q = rotate(project("q"));
    auto * k = rotate(project("k"));
    auto * v = project("v");
    const int at = position_ % capacity();
    auto * kc = keys_[i];
    auto * vc = values_[i];
    g.copy(ggml_permute(c, k, 0, 2, 1, 3), ggml_view_4d(c, kc, d, 2, s_.heads, 2, kc->nb[1], kc->nb[2], kc->nb[3], at * kc->nb[1]));
    g.copy(ggml_permute(c, v, 1, 2, 0, 3), ggml_view_4d(c, vc, 2, d, s_.heads, 2, vc->nb[1], vc->nb[2], vc->nb[3], at * vc->nb[0]));
    auto * scores = mul_mat(c, kc, ggml_cont(c, ggml_permute(c, q, 0, 2, 1, 3)));
    scores = ggml_soft_max_ext(c, scores, mask, 1.0f / std::sqrt((float) d), 0.0f);
    auto * out = ggml_cont(c, ggml_permute(c, mul_mat(c, vc, scores), 0, 2, 1, 3));
    auto * attn = mul_mat(c, tensor("self_attn.o_proj.weight"), ggml_reshape_3d(c, out, s_.dim, 2, 2));
    x = ggml_add(c, x, ggml_mul(c, attn, tensor("self_attn_layer_scale.scale")));
    auto * h = mul_mat(c, tensor("mlp.fc1.weight"), norm(x, "post_attention_layernorm"));
    h = mul_mat(c, tensor("mlp.fc2.weight"), ggml_gelu_erf(c, h));
    return ggml_add(c, x, ggml_mul(c, h, tensor("mlp_layer_scale.scale")));
}

std::vector<float> Mimi::step(const float * a, const float * b) {
    if (position_ > std::numeric_limits<int32_t>::max() - 2)
        throw Error(Fault::OutOfRange, "Mimi exhausted its position range; start a new conversation");
    const int history = s_.delay + kHalfWidth, length = history + kSamples;
    std::copy_n(a, kSamples, audio_.begin() + history);
    std::copy_n(b, kSamples, audio_.begin() + length + history);
    Graph g(2048);
    ggml_context * c = g.ctx();
    auto * input = g.input(audio_, length, 1, 2);
    auto * x = encode(g, ggml_cont(c, ggml_view_3d(c, input, kSamples + 2 * kHalfWidth, 1, 2, input->nb[1], input->nb[2], 0)));
    for (int i : {0, length}) std::copy_n(audio_.begin() + i + kSamples, history, audio_.begin() + i);

    std::vector<float> mask(2 * capacity(), -INFINITY);
    for (int t = 0; t < 2; ++t) {
        const int now = position_ + t;
        for (int j = std::max(0, now + 1 - s_.window); j <= now; ++j) mask[t * capacity() + j % capacity()] = 0.0f;
    }
    auto * visible = g.input(mask, capacity(), 2);
    auto * pos = g.input(std::vector<int32_t>{position_, position_ + 1}, 2);
    // VAP normalizes each pair of consecutive frames together, then mixes the nine layers per speaker.
    auto * weights = ggml_soft_max(c, m_.tensor("layer_logits.mimi"));
    ggml_tensor * sum = nullptr;
    for (int i = 0; i <= s_.layers; ++i) {
        if (i) x = block(g, x, i - 1, pos, visible);
        auto * normalized = ggml_norm(c, ggml_reshape_2d(c, x, 2 * s_.dim, 2), 1e-5f);
        auto * y = ggml_mul(c, normalized, ggml_view_1d(c, weights, 1, i * weights->nb[0]));
        sum = sum ? ggml_add(c, sum, y) : y;
    }
    auto * result = ggml_add(c, mul_mat(c, m_.tensor("proj.mimi.weight"), sum), m_.tensor("proj.mimi.bias"));
    g.output(result);
    g.compute(backend_, allocator_.get());
    position_ += 2;
    return Graph::read(result);
}

}  // namespace

void mimi_tensors(const ModelFile & m, std::vector<TensorSpec> & t) {
    const ShapeOfMimi s(m);
    const int dim = m.size("maai-vap.dim");
    static const Storage f = float32_storage();
    t.push_back({"mimi.resample", {16, 3}, f});
    s.convolutions([&](const std::string & name, int in, int out, int width, int) {
        add_block(t, name, {{".weight", {width, in, out}, f}, {".bias", {out}, f}});
    });
    const int d = s.dim;
    add_numbered(t, "mimi.blk.", s.layers, {
        {"input_layernorm.weight", {d}, f}, {"input_layernorm.bias", {d}, f},
        {"post_attention_layernorm.weight", {d}, f}, {"post_attention_layernorm.bias", {d}, f},
        {"self_attn.q_proj.weight", {d, d}, f}, {"self_attn.k_proj.weight", {d, d}, f},
        {"self_attn.v_proj.weight", {d, d}, f}, {"self_attn.o_proj.weight", {d, d}, f},
        {"self_attn_layer_scale.scale", {d}, f}, {"mlp_layer_scale.scale", {d}, f},
        {"mlp.fc1.weight", {d, s.ff}, f}, {"mlp.fc2.weight", {s.ff, d}, f},
    });
    t.push_back({"layer_logits.mimi", {s.layers + 1}, f});
    t.push_back({"proj.mimi.weight", {2 * d, dim}, f});
    t.push_back({"proj.mimi.bias", {dim}, f});
}

std::unique_ptr<Encoder> make_mimi(const ModelFile & m, ggml_backend_t backend) {
    return std::make_unique<Mimi>(m, backend);
}

}  // namespace maai_vap
