#include "acoustic.h"

#include <algorithm>
#include <cmath>
#include <numeric>

#include "error.h"

namespace zonos3 {

using Tensor = ggml_tensor *;

std::vector<float> evaluate(Graph & graph, ggml_backend_t backend, Tensor result) {
    std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)> a(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend)), ggml_gallocr_free);
    if (!a) throw Error(Fault::OutOfMemory, "cannot allocate the ZONOS3-Small input graph");
    graph.output(result);
    graph.compute(backend, a.get());
    return Graph::read(result);
}

// Every query block has its own key window. Rotary phases start at the window's first key, so that even
// near the end of a long recording the wave encoder never subtracts two large float32 angles.
Tensor attention(Graph & graph, Tensor qkv, int hd, float period, int history, int ahead, Tensor temperature) {
    auto * c = graph.ctx();
    const int d = (int) qkv->ne[0] / 3, n = (int) qkv->ne[1], heads = d / hd;
    Tensor result = nullptr;
    for (int begin = 0; begin < n; begin += 256) {
        const int count = std::min(256, n - begin);
        const int first = std::max(0, begin - history + 1), end = std::min(n, begin + count + ahead);
        const int keys = end - first;
        auto slice = [&](int part, int start, int rows) {
            Tensor view = ggml_view_3d(c, qkv, hd, heads, rows, hd * sizeof(float), qkv->nb[1], start * qkv->nb[1] + part * d * sizeof(float));
            return ggml_cont(c, view);
        };
        auto rotate = [&](Tensor x, int offset) {
            std::vector<int32_t> pos(x->ne[2]);
            std::iota(pos.begin(), pos.end(), offset);
            return ggml_rope_ext(c, x, graph.input(pos, (int64_t) pos.size()), nullptr, hd, GGML_ROPE_TYPE_NORMAL, 0, period, 1, 0, 1, 0, 0);
        };
        Tensor q = slice(0, begin, count), k = slice(1, first, keys), v = slice(2, first, keys);
        if (temperature) {
            q = ggml_mul(c, ggml_rms_norm(c, q, 1e-6f), temperature);
            k = ggml_rms_norm(c, k, 1e-6f);
        }
        q = ggml_permute(c, rotate(q, begin - first), 0, 2, 1, 3);
        k = ggml_permute(c, rotate(k, 0), 0, 2, 1, 3);
        Tensor mask = nullptr;
        if (!temperature) {
            std::vector<float> values((size_t) keys * count);
            for (int i = 0; i < count; ++i) {
                for (int j = 0; j < keys; ++j) {
                    const int delta = begin + i - first - j;
                    if (delta >= history || delta < -ahead) values[i * keys + j] = -INFINITY;
                }
            }
            mask = graph.input(values, keys, count);
        }
        Tensor scores = ggml_soft_max_ext(c, mul_mat(c, k, q), mask, 1.0f / std::sqrt((float) hd), 0);
        Tensor weighted = mul_mat(c, ggml_cont(c, ggml_permute(c, v, 1, 2, 0, 3)), scores);
        Tensor block = ggml_reshape_2d(c, ggml_cont(c, ggml_permute(c, weighted, 0, 2, 1, 3)), d, count);
        result = result ? ggml_concat(c, result, block, 1) : block;
    }
    return result;
}

Tensor acoustic_layers(Graph & g, const ModelFile & model, const std::string & p, Tensor h, int layers,
                       float eps, float period, int history, int ahead) {
    auto * c = g.ctx();
    for (int j = 0; j < layers; ++j) {
        const auto b = p + "layers." + std::to_string(j) + ".";
        auto weight = [&](const std::string & key) { return model.tensor(b + key); };
        auto norm = [&](const std::string & key) {
            return ggml_add(c, ggml_mul(c, ggml_norm(c, h, eps), weight(key + ".weight")), weight(key + ".bias"));
        };
        Tensor qkv = mul_mat(c, weight("qkv.weight"), norm("norm1"));
        Tensor a = attention(g, qkv, 64, period, history, ahead, nullptr);
        h = ggml_add(c, h, ggml_mul(c, mul_mat(c, weight("attention_out.weight"), a), weight("attention_scale")));
        Tensor ff = ggml_gelu_erf(c, mul_mat(c, weight("ffn.0.weight"), norm("norm2")));
        h = ggml_add(c, h, ggml_mul(c, mul_mat(c, weight("ffn.3.weight"), ff), weight("ffn_scale")));
    }
    return h;
}

}  // namespace zonos3
