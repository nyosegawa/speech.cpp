#include "encoder.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <string>

#include "error.h"
#include "graph.h"
#include "nemo-frontend.h"

namespace maai_vap {
namespace {

const std::string prefix = "maai-vap.nemotron.";
const Storage f32 = float32_storage();

std::string layer(int i) { return "nemo.layers." + std::to_string(i) + "."; }

struct Config {
    int width, heads, window, kernel, channels, layers, padding;
    float scale, eps;

    explicit Config(const ModelFile & m)
        : width(m.size(prefix + "hidden_size")), heads(m.size(prefix + "num_attention_heads")),
          window(m.size(prefix + "sliding_window")), kernel(m.size(prefix + "conv_kernel_size")),
          channels(m.size(prefix + "subsampling_conv_channels")), layers(m.count(prefix + "num_hidden_layers")),
          padding(m.size(prefix + "pre_pad")), scale(m.f32(prefix + "input_scale")), eps(m.f32(prefix + "layer_norm_eps")) {}
};

}  // namespace

void nemotron_tensors(const ModelFile & m, std::vector<TensorSpec> & t) {
    const Config c(m);
    const auto require = [&](bool ok, const std::string & key) {
        if (!ok) throw Error(Fault::File, m.path() + " has an invalid " + prefix + key + "; " + m.remedy());
    };
    const std::string front = prefix + "frontend.";
    require(m.size(front + "n_fft") == 512, "frontend.n_fft");
    require(m.size(front + "hop_length") == 160, "frontend.hop_length");
    require(m.size(front + "n_mels") == 128, "frontend.n_mels");
    require(m.size(front + "win_length") == 400, "frontend.win_length");
    require(std::isfinite(m.f32(front + "preemphasis")), "frontend.preemphasis");
    require(m.f32(front + "log_guard") > 0 && std::isfinite(m.f32(front + "log_guard")), "frontend.log_guard");
    require(c.padding == 200, "pre_pad");
    if (m.u32("maai-vap.input_delay_samples") != 80) {
        throw Error(Fault::File, m.path() + " needs maai-vap.input_delay_samples = 80 for Nemotron; " + m.remedy());
    }
    require(m.size(prefix + "subsampling_conv_kernel_size") == 3, "subsampling_conv_kernel_size");
    require(m.size(prefix + "subsampling_conv_stride") == 2, "subsampling_conv_stride");
    require(m.size(prefix + "subsampling_factor") == 8, "subsampling_factor");
    require(c.width == 1024, "hidden_size");
    require(c.heads == 8, "num_attention_heads");
    require(c.channels == 256, "subsampling_conv_channels");
    require(c.layers == 24, "num_hidden_layers");
    require(c.window == 57 || c.window == 71, "sliding_window");
    require(c.kernel == 9, "conv_kernel_size");
    require(std::isfinite(c.scale) && c.scale > 0, "input_scale");
    require(std::isfinite(c.eps) && c.eps > 0, "layer_norm_eps");

    const int64_t d = c.width, h = c.heads, w = c.window, k = c.kernel, sub = c.channels;
    const int64_t inner = m.size(prefix + "intermediate_size"), out = m.size("maai-vap.dim");
    require(inner == 4096, "intermediate_size");
    t.push_back({"frontend.window", {400}, f32});
    t.push_back({"frontend.filterbank", {257, 128}, f32});
    t.push_back({"nemo.s0", {1, 131}, f32});
    t.push_back({"nemo.s1", {sub, 68}, f32});
    t.push_back({"nemo.s2", {sub, 36}, f32});
    add_block(t, "nemo.subsampling.", {
        {"conv_in.weight", {3, 3, 1, sub}, f32}, {"conv_in.bias", {sub}, f32},
        {"linear.weight", {17 * sub, d}, f32}, {"linear.bias", {d}, f32},
    });
    add_numbered(t, "nemo.subsampling.layers.", 2, {
        {"depthwise_conv.weight", {3, 3, 1, sub}, f32}, {"depthwise_conv.bias", {sub}, f32},
        {"pointwise_conv.weight", {sub, sub}, f32}, {"pointwise_conv.bias", {sub}, f32},
    });
    for (int i = 0; i < c.layers; ++i) {
        const std::string p = layer(i);
        for (const char * norm : {"norm_feed_forward1", "norm_self_att", "norm_conv", "conv.norm", "norm_feed_forward2", "norm_out"}) {
            add_block(t, p + norm, {{".weight", {d}, f32}, {".bias", {d}, f32}});
        }
        for (const char * ff : {"feed_forward1", "feed_forward2"}) {
            add_block(t, p + ff, {{".linear1.weight", {d, inner}, f32}, {".linear2.weight", {inner, d}, f32}});
        }
        for (const char * proj : {"q", "k", "v", "o"}) {
            t.push_back({p + "self_attn." + proj + "_proj.weight", {d, d}, f32});
        }
        add_block(t, p, {
            {"self_attn.bias_u", {d / h, h}, f32}, {"self_attn.bias_v", {d / h, h}, f32},
            {"relk", {d / h, w, h}, f32}, {"kb", {d / h, w - 1, h}, f32}, {"vb", {d / h, w - 1, h}, f32},
            {"conv.pointwise_conv1.weight", {d, 2 * d}, f32}, {"conv.pointwise_conv2.weight", {d, d}, f32},
            {"conv.depthwise_conv.weight", {k, d}, f32}, {"cb", {k - 1, d}, f32},
        });
    }
    t.push_back({"layer_logits.nemotron", {(int64_t) c.layers + 1}, f32});
    t.push_back({"proj.nemotron.weight", {d, out}, f32});
    t.push_back({"proj.nemotron.bias", {out}, f32});
}

namespace {

using Tensor = ggml_tensor *;

class Nemotron final : public Encoder {
public:
    Nemotron(const ModelFile & m, ggml_backend_t backend)
        : m_(m), backend_(backend), c_(m), front_(m, prefix, false),
          alloc_(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend)), ggml_gallocr_free),
          state_(ggml_init({ggml_tensor_overhead() * (3 + 3 * (size_t) c_.layers), nullptr, true}), ggml_free),
          mask_(c_.window, -std::numeric_limits<float>::infinity()) {
        if (!alloc_ || !state_) throw Error(Fault::OutOfMemory, "cannot allocate the Nemotron stream");
        // The state supplied by MaAI follows encoder frame zero, which sees only the leading zeros. Each
        // speaker starts with that state, then the graph shifts each cache by one position per prediction.
        std::vector<std::pair<Tensor, Tensor>> initial;
        auto cache = [&](const std::string & name) {
            Tensor src = m.tensor(name);
            Tensor dst = ggml_new_tensor_4d(state_.get(), GGML_TYPE_F32, src->ne[0], src->ne[1], src->ne[2], 2);
            initial.emplace_back(src, dst);
            return dst;
        };
        for (int i = 0; i < 3; ++i) sub_[i] = cache("nemo.s" + std::to_string(i));
        for (int i = 0; i < c_.layers; ++i) {
            const std::string p = layer(i);
            history_.push_back({cache(p + "kb"), cache(p + "vb"), cache(p + "cb")});
        }
        buffer_.reset(ggml_backend_alloc_ctx_tensors(state_.get(), backend));
        if (!buffer_) throw Error(Fault::OutOfMemory, "cannot allocate the Nemotron caches");
        for (auto [src, dst] : initial) {
            const auto data = Graph::read(src);
            for (int b = 0; b < 2; ++b) ggml_backend_tensor_set(dst, data.data(), b * ggml_nbytes(src), ggml_nbytes(src));
        }

        const int padding = c_.padding + (int) m.u32("maai-vap.input_delay_samples");
        for (auto & x : samples_) x.resize(padding + front_.hop_length() + 1280);
        mel_ = graph_.input(std::vector<float>(2 * 128 * 8), 1, 128, 8, 2);
        mask_.back() = 0.0f;
        bias_ = graph_.input(mask_, c_.window);
        output_ = project(subsample());
        graph_.output(output_);
    }

    std::vector<float> step(const float * a, const float * b) override {
        // Encoder frame t+1 reads log-mel frames 8t+1 through 8t+8. The saved tail includes one extra hop
        // before the padded signal so that all eight FFT windows fit, even across a chunk boundary.
        std::vector<double> mel(2 * 8 * 128);
        for (int i = 0; i < 2; ++i) {
            auto & x = samples_[i];
            const float * in = i == 0 ? a : b;
            front_.preemphasize(in, 1280, false, prev_[i], x.data() + x.size() - 1280);
            prev_[i] = in[1279];
            front_.log_mel(x.data(), 0, (int64_t) x.size(), 2, 8, mel.data() + 8 * 128 * i);
            std::copy(x.begin() + 1280, x.end(), x.begin());
        }
        graph_.set(mel_, std::vector<float>(mel.begin(), mel.end()));
        mask_[mask_.size() - 1 - past_] = 0.0f;
        graph_.set(bias_, mask_);
        if (!ready_) {
            graph_.compute(backend_, alloc_.get());
            ready_ = true;
        } else {
            graph_.compute_again(backend_);
        }
        past_ = std::min(past_ + 1, c_.window - 1);
        return Graph::read(output_);
    }

private:
    struct History { Tensor keys, values, conv; };
    const ModelFile & m_;
    ggml_backend_t backend_;
    Config c_;
    NemoFrontend front_;
    std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)> alloc_;
    std::unique_ptr<ggml_context, decltype(&ggml_free)> state_;
    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer_{nullptr, ggml_backend_buffer_free};
    std::array<Tensor, 3> sub_;
    std::vector<History> history_;
    std::array<std::vector<float>, 2> samples_;
    float prev_[2] = {};
    std::vector<float> mask_;
    int past_ = 1;
    bool ready_ = false;
    Graph graph_{8192};
    ggml_context * ctx_ = graph_.ctx();
    Tensor mel_, bias_, output_;

    // Keeping products in F32 raises the projection SNR from 55 to 111 dB on Metal (jp_kyoto MC,
    // 76 frames of MaAI's example, M5, 2026-12-24). The two channels share each matrix product.
    Tensor linear(Tensor x, const std::string & name, bool bias = false) {
        Tensor y = mul_mat_f32_activations(ctx_, m_.tensor(name + ".weight"), x);
        return bias ? ggml_add(ctx_, y, m_.tensor(name + ".bias")) : y;
    }

    Tensor norm(Tensor x, const std::string & name) {
        Tensor y = ggml_mul(ctx_, ggml_norm(ctx_, x, c_.eps), m_.tensor(name + ".weight"));
        return ggml_add(ctx_, y, m_.tensor(name + ".bias"));
    }

    Tensor append(Tensor cache, Tensor x, int axis) {
        Tensor all = ggml_concat(ctx_, cache, x, axis);
        Tensor last = ggml_view_4d(ctx_, all, cache->ne[0], cache->ne[1], cache->ne[2], 2, all->nb[1], all->nb[2], all->nb[3],
                                   x->ne[axis] * all->nb[axis]);
        graph_.copy(last, cache);
        return all;
    }

    Tensor subsample() {
        // All three convolutions take the last input frame of the preceding step and an even number of
        // new frames. They halve the time axis and leave 65, 33 and 17 frequency bins respectively.
        const std::string p = "nemo.subsampling.";
        Tensor x = mel_;
        const int ch = c_.channels;
        for (int i = 0; i < 3; ++i) {
            x = ggml_pad_ext(ctx_, x, 0, 0, 2, 1, 0, 0, 0, 0);
            x = append(sub_[i], x, 2);
            const int64_t width = (x->ne[1] - 1) / 2, steps = (x->ne[2] - 1) / 2;
            if (i == 0) {
                Tensor w = m_.tensor(p + "conv_in.weight");
                x = ggml_reshape_4d(ctx_, x, x->ne[1], x->ne[2], 1, 2);
                x = ggml_im2col(ctx_, w, x, 2, 2, 0, 0, 1, 1, true, GGML_TYPE_F32);
                x = mul_mat_f32_activations(ctx_, ggml_reshape_2d(ctx_, w, 9, ch), ggml_reshape_2d(ctx_, x, 9, width * steps * 2));
                x = ggml_add(ctx_, x, m_.tensor(p + "conv_in.bias"));
            } else {
                const std::string q = p + "layers." + std::to_string(i - 1);
                // The CPU and Vulkan read channel-fastest kernels for channel-fastest depthwise convolution.
                Tensor w = m_.tensor(q + ".depthwise_conv.weight");
                w = ggml_permute(ctx_, ggml_cont(ctx_, ggml_permute(ctx_, w, 2, 3, 1, 0)), 3, 2, 0, 1);
                x = ggml_conv_2d_dw_direct(ctx_, w, ggml_permute(ctx_, x, 2, 0, 1, 3), 2, 2, 0, 0, 1, 1);
                x = ggml_reshape_2d(ctx_, ggml_permute(ctx_, x, 1, 2, 0, 3), ch, width * steps * 2);
                x = ggml_add(ctx_, x, m_.tensor(q + ".depthwise_conv.bias"));
                x = linear(x, q + ".pointwise_conv", true);
            }
            x = ggml_reshape_4d(ctx_, ggml_relu(ctx_, x), ch, width, steps, 2);
        }
        x = ggml_reshape_2d(ctx_, ggml_cont(ctx_, ggml_permute(ctx_, x, 1, 0, 2, 3)), ch * x->ne[1], 2);
        return ggml_scale(ctx_, linear(x, p + "linear", true), c_.scale);
    }

    Tensor feed_forward(Tensor x, const std::string & p, const char * name) {
        Tensor h = norm(x, p + "norm_" + name);
        h = ggml_silu(ctx_, linear(h, p + name + ".linear1"));
        return ggml_add(ctx_, x, ggml_scale(ctx_, linear(h, p + name + ".linear2"), 0.5f));
    }

    Tensor attend(Tensor x, const std::string & p, const History & cache) {
        const std::string a = p + "self_attn.";
        const int h = c_.heads, d = c_.width / h;
        Tensor in = norm(x, p + "norm_self_att");
        auto split = [&](const char * name) { return ggml_reshape_4d(ctx_, linear(in, a + name), d, 1, h, 2); };
        Tensor q = split("q_proj");
        Tensor k = append(cache.keys, split("k_proj"), 1);
        Tensor v = append(cache.values, split("v_proj"), 1);
        auto query = [&](const char * name) {
            return ggml_add(ctx_, q, ggml_reshape_3d(ctx_, m_.tensor(a + name), d, 1, h));
        };
        Tensor ac = mul_mat_f32_activations(ctx_, k, query("bias_u"));
        Tensor bd = mul_mat_f32_activations(ctx_, m_.tensor(p + "relk"), query("bias_v"));
        Tensor scores = ggml_scale(ctx_, ggml_add(ctx_, ac, bd), 1.0f / std::sqrt((float) d));
        Tensor weights = ggml_soft_max(ctx_, ggml_add(ctx_, scores, bias_));
        Tensor values = ggml_cont(ctx_, ggml_transpose(ctx_, v));
        Tensor out = ggml_reshape_2d(ctx_, mul_mat_f32_activations(ctx_, values, weights), c_.width, 2);
        return ggml_add(ctx_, x, linear(out, a + "o_proj"));
    }

    Tensor convolve(Tensor x, const std::string & p, Tensor cache) {
        Tensor both = linear(norm(x, p + "norm_conv"), p + "conv.pointwise_conv1");
        const int d = c_.width;
        Tensor left = ggml_view_2d(ctx_, both, d, 2, both->nb[1], 0);
        Tensor right = ggml_view_2d(ctx_, both, d, 2, both->nb[1], d * sizeof(float));
        Tensor gate = ggml_mul(ctx_, left, ggml_sigmoid(ctx_, ggml_cont(ctx_, right)));
        Tensor conv = append(cache, ggml_reshape_4d(ctx_, gate, 1, d, 1, 2), 0);
        Tensor taps = ggml_mul(ctx_, conv, m_.tensor(p + "conv.depthwise_conv.weight"));
        Tensor y = ggml_reshape_2d(ctx_, ggml_sum_rows(ctx_, taps), d, 2);
        y = ggml_silu(ctx_, norm(y, p + "conv.norm"));
        return ggml_add(ctx_, x, linear(y, p + "conv.pointwise_conv2"));
    }

    Tensor project(Tensor x) {
        Tensor weights = ggml_soft_max(ctx_, m_.tensor("layer_logits.nemotron"));
        auto mix = [&](int i) {
            Tensor weight = ggml_view_1d(ctx_, weights, 1, i * sizeof(float));
            return ggml_mul(ctx_, ggml_norm(ctx_, x, c_.eps), weight);
        };
        Tensor sum = mix(0);
        for (int i = 0; i < c_.layers; ++i) {
            const std::string p = layer(i);
            x = feed_forward(x, p, "feed_forward1");
            x = attend(x, p, history_[i]);
            x = convolve(x, p, history_[i].conv);
            x = norm(feed_forward(x, p, "feed_forward2"), p + "norm_out");
            sum = ggml_add(ctx_, sum, mix(i + 1));
        }
        return linear(sum, "proj.nemotron", true);
    }
};

}  // namespace

std::unique_ptr<Encoder> make_nemotron(const ModelFile & m, ggml_backend_t backend) {
    return std::make_unique<Nemotron>(m, backend);
}

}  // namespace maai_vap
