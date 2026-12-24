#include "predictor.h"

#include <algorithm>
#include <cmath>
#include <string>

#include "error.h"
#include "graph.h"

namespace maai_vap {
namespace {

using T = ggml_tensor *;

Prediction probabilities(const std::vector<float> & vad, const std::vector<float> & states) {
    Prediction p{};
    // Bit 4s + b of a class is speaker s's activity in bin b, with the first bin in the least significant bit.
    for (int s = 0; s < 2; ++s) {
        p.vad[s] = vad[s];
        for (int b = 0; b < 4; ++b) {
            for (int i = 0; i < 256; ++i) {
                if (i & (1 << (4 * s + b))) p.bins[s][b] += states[i];
            }
        }
        p.now[s] = p.bins[s][0] + p.bins[s][1];
        p.future[s] = p.bins[s][2] + p.bins[s][3];
    }
    for (auto * pair : {p.now, p.future}) {
        const float sum = pair[0] + pair[1] + 1e-5f;
        pair[0] /= sum;
        pair[1] /= sum;
    }
    for (float x : {p.now[0], p.future[0], p.vad[0], p.vad[1]}) {
        if (!std::isfinite(x)) throw Error(Fault::Device, "MaAI VAP produced non-finite probabilities; check the weights and input levels");
    }
    return p;
}

}  // namespace

struct Predictor::Trunk {
    const ModelFile & m;
    ggml_backend_t backend;
    int d, heads, ch, cross, window, slot = 0, rows = 0;
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx;
    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer{nullptr, ggml_backend_buffer_free};
    std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)> allocator;
    std::vector<T> keys, values;

    Trunk(const ModelFile & file, ggml_backend_t device)
        : m(file), backend(device), d(m.size("maai-vap.dim")), heads(m.size("maai-vap.heads")),
          ch(m.size("maai-vap.ch_layers")), cross(m.size("maai-vap.cross_layers")), window(m.size("maai-vap.window")),
          ctx(ggml_init({ggml_tensor_overhead() * 2 * (ch + 2 * cross), nullptr, true}), ggml_free),
          allocator(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend)), ggml_gallocr_free) {
        if (!ctx || !allocator) throw Error(Fault::OutOfMemory, "cannot create the VAP attention graph");
        for (int i = 0; i < ch + 2 * cross; ++i) {
            keys.push_back(ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, d / heads, window, heads * 2));
            values.push_back(ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, window, d / heads, heads * 2));
        }
        buffer.reset(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
        if (!buffer) throw Error(Fault::OutOfMemory, "cannot allocate the VAP attention history");
    }

    T norm(ggml_context * c, T x, const std::string & p) {
        return ggml_add(c, ggml_mul(c, ggml_norm(c, x, 1e-5f), m.tensor(p + ".weight")), m.tensor(p + ".bias"));
    }

    T attend(Graph & g, T x, T source, const std::string & p, int layer, T bias) {
        auto * c = g.ctx();
        const int h = d / heads, count = 2 * heads;
        auto project = [&](T input, const char * name) {
            return ggml_reshape_3d(c, mul_mat(c, m.tensor(p + name), input), h, 1, count);
        };
        T q = project(x, ".query.weight");
        T k = project(source, ".key.weight");
        T v = project(source, ".value.weight");
        T kc = keys[layer], vc = values[layer];
        g.copy(k, ggml_view_3d(c, kc, h, 1, count, kc->nb[1], kc->nb[2], slot * kc->nb[1]));
        g.copy(ggml_reshape_3d(c, v, 1, h, count), ggml_view_3d(c, vc, 1, h, count, vc->nb[1], vc->nb[2], slot * vc->nb[0]));
        T scores = mul_mat(c, ggml_view_3d(c, kc, h, rows, count, kc->nb[1], kc->nb[2], 0), q);
        // MaAI scales the dot product by the full channel width, before adding the positional bias.
        scores = ggml_soft_max(c, ggml_add(c, ggml_scale(c, scores, 1.0f / std::sqrt((float) d)), bias));
        T out = mul_mat(c, ggml_view_3d(c, vc, rows, h, count, vc->nb[1], vc->nb[2], 0), scores);
        return mul_mat(c, m.tensor(p + ".proj.weight"), ggml_reshape_2d(c, out, d, 2));
    }

    Prediction run(const std::vector<float> & encoded, std::vector<float> * logits) {
        Graph g(4096);
        auto * c = g.ctx();
        rows = std::min(window, rows + 1);
        // The oldest position moves around the ring. Keys and values stay in place, only their ALiBi positions move.
        std::vector<float> pos(rows);
        for (int i = 0; i < rows; ++i) pos[i] = (i + rows - 1 - slot) % rows;
        T bias = mul_mat(c, g.input(pos, 1, rows), ggml_reshape_2d(c, m.tensor("alibi"), 1, heads));
        bias = ggml_reshape_3d(c, bias, rows, 1, heads);
        T x = g.input(encoded, d, 2);
        int layer = 0;
        for (int i = 0; i < ch + cross; ++i) {
            std::string p = i < ch ? "ar_channel.layers." + std::to_string(i) : "ar.layers." + std::to_string(i - ch);
            T previous = x;
            T y = norm(c, x, p + ".ln_self_attn");
            x = ggml_add(c, x, attend(g, y, y, p + ".mha", layer++, bias));
            if (i >= ch) {
                T source = ggml_concat(c, ggml_view_1d(c, previous, d, previous->nb[1]), ggml_view_1d(c, previous, d, 0), 1);
                y = norm(c, x, p + ".ln_src_attn");
                x = ggml_add(c, x, attend(g, y, norm(c, source, p + ".ln_src_kv"), p + ".mha_cross", layer++, bias));
            }
            y = norm(c, x, p + ".ln_ffnetwork");
            y = ggml_gelu_erf(c, mul_mat(c, m.tensor(p + ".ffnetwork.0.weight"), y));
            x = ggml_add(c, x, mul_mat(c, m.tensor(p + ".ffnetwork.3.weight"), y));
        }
        T vad = ggml_sigmoid(c, ggml_add(c, mul_mat(c, m.tensor("va_classifier.weight"), x), m.tensor("va_classifier.bias")));
        auto combine = [&](const char * name, int channel) {
            T y = mul_mat(c, m.tensor(name), ggml_view_1d(c, x, d, channel * x->nb[1]));
            return ggml_gelu_erf(c, norm(c, y, "ar.combinator.ln"));
        };
        T both = ggml_add(c, combine("ar.combinator.h0_a.weight", 0), combine("ar.combinator.h0_b.weight", 1));
        T z = ggml_add(c, mul_mat(c, m.tensor("vap_head.weight"), both), m.tensor("vap_head.bias"));
        T states = ggml_soft_max(c, z);
        g.output(vad);
        if (logits) g.output(z);
        g.output(states);
        g.compute(backend, allocator.get());
        if (logits) *logits = Graph::read(z);
        slot = (slot + 1) % window;
        return probabilities(Graph::read(vad), Graph::read(states));
    }
};

Predictor::Predictor(const ModelFile & m, ggml_backend_t backend) : trunk_(std::make_unique<Trunk>(m, backend)) {
    const std::string size = m.str("maai-vap.size");
    teacher_ = size == "large";
    if (size == "small") encoders_.push_back(make_cpc(m, backend));
    if (size == "medium" || size == "medium+") encoders_.push_back(make_mimi(m, backend));
    if (size == "medium+") encoders_.push_back(make_nemotron(m, backend));
    if (teacher_) {
        encoders_.push_back(make_voxtral(m, backend));
        const std::vector<float> silence(m.size("maai-vap.frame_samples"));
        for (uint32_t i = 0; i < m.u32("maai-vap.voxtral.n_left"); ++i) predict(encode(silence.data(), silence.data()));
    }
}

Predictor::Predictor(const ModelFile & m, ggml_backend_t backend, const std::vector<float> & prefix)
    : trunk_(std::make_unique<Trunk>(m, backend)), teacher_(m.str("maai-vap.size") == "large") {
    const size_t width = 2 * trunk_->d;
    if (prefix.size() != width * (teacher_ ? m.u32("maai-vap.voxtral.n_left") : 0)) {
        throw Error(Fault::InvalidArgument, "wrong number of VAP prefix features; regenerate the reference dump");
    }
    for (size_t i = 0; i < prefix.size(); i += width) predict(std::vector<float>(prefix.begin() + i, prefix.begin() + i + width));
}

Predictor::~Predictor() = default;

std::vector<float> Predictor::encode(const float * a, const float * b) {
    if (encoders_.empty()) throw Error(Fault::InvalidArgument, "this VAP check takes reference features, not audio");
    auto x = encoders_.front()->step(a, b);
    if (encoders_.size() == 2) {
        auto y = encoders_[1]->step(a, b);
        for (size_t i = 0; i < x.size(); ++i) x[i] += y[i];
    }
    if (!teacher_) for (float & value : x) value = std::max(value, 0.0f);
    return x;
}

Prediction Predictor::predict(const std::vector<float> & encoded, std::vector<float> * logits) {
    return trunk_->run(encoded, logits);
}

}  // namespace maai_vap
