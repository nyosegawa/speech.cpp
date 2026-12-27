#include "mixers.h"

namespace zonos3 {

using Tensor = ggml_tensor *;

Tensor residual(Graph & graph, const std::vector<Tensor> & bank, Tensor partial, Tensor queries, int index, float eps) {
    if (bank.empty()) return partial;
    auto * c = graph.ctx();
    const int64_t d = partial->ne[0], n = partial->ne[1], count = (int64_t) bank.size() + 1;
    Tensor query = ggml_view_1d(c, queries, d, index * queries->nb[1]);
    Tensor logits = nullptr;
    for (int64_t i = 0; i < count; ++i) {
        Tensor source = i + 1 == count ? partial : bank[i];
        Tensor score = ggml_sum_rows(c, ggml_mul(c, ggml_rms_norm(c, source, eps), query));
        logits = logits ? ggml_concat(c, logits, score, 0) : score;
    }
    Tensor weights = ggml_soft_max(c, logits);
    Tensor result = nullptr;
    for (int64_t i = 0; i < count; ++i) {
        Tensor source = i + 1 == count ? partial : bank[i];
        Tensor scale = ggml_view_2d(c, weights, 1, n, weights->nb[1], i * weights->nb[0]);
        Tensor term = ggml_mul(c, source, scale);
        result = result ? ggml_add(c, result, term) : term;
    }
    return result;
}

Tensor attention(Graph & graph, const ModelFile & m, int layer, Tensor input,
                 KeysValues & cache, int64_t first, Tensor pos, Tensor mask) {
    auto * c = graph.ctx();
    const std::string p = "blk." + std::to_string(layer) + ".";
    const int64_t n = input->ne[1];
    Tensor raw = mul_mat(c, m.tensor(p + "attn_in"), input);
    auto slice = [&](int start, int count) {
        return ggml_cont(c, ggml_view_2d(c, raw, count, n, raw->nb[1], start * sizeof(float)));
    };
    auto rotate = [&](Tensor x) {
        return ggml_rope_ext(c, x, pos, nullptr, 128, GGML_ROPE_TYPE_NORMAL, 0, m.f32("lm.period"), 1, 0, 1, 0, 0);
    };
    Tensor q = ggml_reshape_3d(c, slice(0, 4096), 128, 32, n);
    Tensor k = ggml_reshape_3d(c, slice(4096, 512), 128, 4, n);
    Tensor v = ggml_reshape_3d(c, slice(4608, 512), 128, 4, n);
    Tensor gate = ggml_sigmoid(c, ggml_reshape_3d(c, slice(5120, 32), 1, 32, n));
    Tensor temp = ggml_reshape_2d(c, m.tensor(p + "temp_abs"), 1, 32);
    q = rotate(ggml_mul(c, ggml_rms_norm(c, q, 1e-6f), temp));
    k = rotate(ggml_rms_norm(c, k, 1e-6f));
    Tensor values = cache.attend(graph, layer / 4, q, k, v, first, mask);
    Tensor gated = ggml_mul(c, ggml_reshape_3d(c, values, 128, 32, n), gate);
    return mul_mat(c, m.tensor(p + "wo"), ggml_reshape_2d(c, gated, 4096, n));
}

Tensor dense(Graph & graph, const ModelFile & m, Tensor input) {
    auto * c = graph.ctx();
    Tensor gate = ggml_silu(c, mul_mat(c, m.tensor("blk.0.gate"), input));
    Tensor up = mul_mat(c, m.tensor("blk.0.up"), input);
    return mul_mat_f32_activations(c, m.tensor("blk.0.down"), ggml_mul(c, up, gate));
}

Selection route(Graph & graph, const ModelFile & m, int layer, Tensor input) {
    auto * c = graph.ctx();
    const std::string p = "blk." + std::to_string(layer) + ".";
    const int64_t n = input->ne[1];
    Tensor rms = ggml_sqrt(c, ggml_scale_bias(c, ggml_mean(c, ggml_sqr(c, input)), 1, m.f32("lm.eps")));
    Tensor logits = ggml_div(c, mul_mat(c, m.tensor(p + "router"), input), rms);
    Tensor chosen = ggml_cont(c, ggml_argsort_top_k(c, ggml_sub(c, logits, m.tensor(p + "bias")), 8));
    Tensor scores = ggml_get_rows(c, ggml_reshape_3d(c, logits, 1, 256, n), chosen);
    return {chosen, ggml_soft_max(c, ggml_reshape_2d(c, scores, 8, n))};
}

Tensor experts(Graph & g, const ModelFile & m, int layer, Tensor x) {
    const auto p = "blk." + std::to_string(layer) + ".";
    auto * c = g.ctx();
    const auto n = x->ne[1];
    auto chosen = route(g, m, layer, x);
    Tensor compressed = ggml_reshape_3d(c, mul_mat(c, m.tensor(p + "compress"), x), 640, 1, n);
    Tensor gate = ggml_silu(c, mul_mat_id(c, m.tensor(p + "gate"), compressed, chosen.ids));
    Tensor up = mul_mat_id(c, m.tensor(p + "up"), compressed, chosen.ids);
    Tensor down = mul_mat_id_f32_activations(c, m.tensor(p + "down"), ggml_mul(c, up, gate), chosen.ids);
    Tensor weighted = ggml_mul(c, down, ggml_reshape_3d(c, chosen.scores, 1, 8, n));
    Tensor sum = nullptr;
    for (int i = 0; i < 8; ++i) {
        Tensor term = ggml_view_2d(c, weighted, 640, n, weighted->nb[2], i * weighted->nb[1]);
        sum = sum ? ggml_add(c, sum, term) : term;
    }
    return mul_mat_f32_activations(c, m.tensor(p + "expand"), sum);
}

}  // namespace zonos3
