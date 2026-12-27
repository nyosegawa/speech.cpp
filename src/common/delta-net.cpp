#include "delta-net.h"

#include <cmath>

#include "error.h"

namespace {

/** The epsilon of the official l2norm() of the Gated DeltaNet's queries and keys: x * rsqrt(sum(x^2) + 1e-6). */
constexpr float kL2Eps = 1e-6f;

}  // namespace

DeltaNet::DeltaNet(ggml_backend_t backend, int layers, int key_dim, int value_dim, int value_heads, int width, int64_t channels) {
    ggml_init_params params = {ggml_tensor_overhead() * (size_t) (2 * layers + 1), nullptr, true};
    ctx = ggml_init(params);
    if (!ctx) throw Error(Fault::OutOfMemory, "cannot create a ggml context");
    for (int l = 0; l < layers; l++) {
        delta.push_back(ggml_new_tensor_3d(ctx, GGML_TYPE_F32, key_dim, value_dim, value_heads));
        conv.push_back(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width - 1, channels));
    }
    buffer = layers > 0 ? ggml_backend_alloc_ctx_tensors(ctx, backend) : nullptr;
    if (layers > 0 && !buffer) {
        ggml_free(ctx);
        throw Error(Fault::OutOfMemory, "cannot allocate the Gated DeltaNet's states");
    }
}

DeltaNet::~DeltaNet() {
    if (buffer) ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
}

ggml_tensor * DeltaNet::mix(Graph & g, const ModelFile & model, const std::string & p, int layer, ggml_tensor * x, float eps) {
    ggml_context * c = g.ctx();
    ggml_tensor * conv_state = conv.at(layer);
    ggml_tensor * state = delta.at(layer);
    const int64_t key_dim = state->ne[0], value_dim = state->ne[1], value_heads = state->ne[2];
    const int64_t conv_width = conv_state->ne[0] + 1, channels = conv_state->ne[1];
    const int64_t n = x->ne[1], keys = (channels - value_heads * value_dim) / 2, key_heads = keys / key_dim;

    // The causal convolution runs over the rows before these, whose inputs the state keeps, and these.
    ggml_tensor * qkv = mul_mat(c, model.tensor(p + "ssm_in_qkv"), x);
    // A single row is its own transpose, which a reshape gives without a copy.
    ggml_tensor * columns = n == 1 ? ggml_reshape_2d(c, qkv, 1, channels) : ggml_cont(c, ggml_transpose(c, qkv));
    ggml_tensor * rows = ggml_concat(c, conv_state, columns, 0);
    g.copy(ggml_view_2d(c, rows, conv_width - 1, channels, rows->nb[1], (size_t) n * rows->nb[0]), conv_state);
    ggml_tensor * mixed = ggml_silu(c, ggml_ssm_conv(c, ggml_reshape_3d(c, rows, conv_width - 1 + n, channels, 1), model.tensor(p + "ssm_conv1d")));
    mixed = ggml_reshape_2d(c, mixed, channels, n);
    // The heads of one row lie together and are read as they are; the rows of a block interleave them with the rest of
    // each row, which a copy gathers.
    const auto contiguous = [&](ggml_tensor * t) { return ggml_is_contiguous(t) ? t : ggml_cont(c, t); };
    const auto heads = [&](int64_t offset, int64_t dim, int64_t count) {
        return contiguous(ggml_view_3d(c, mixed, dim, count, n, (size_t) dim * sizeof(float), mixed->nb[1], (size_t) offset * sizeof(float)));
    };
    // The official l2norm(), x * rsqrt(sum(x^2) + eps), is RMSNorm with eps / dim divided by sqrt(dim).
    const auto l2 = [&](ggml_tensor * t) { return ggml_scale(c, ggml_rms_norm(c, t, kL2Eps / (float) key_dim), 1.0f / std::sqrt((float) key_dim)); };
    ggml_tensor * q = l2(heads(0, key_dim, key_heads));
    ggml_tensor * k = l2(heads(keys, key_dim, key_heads));
    ggml_tensor * v = heads(2 * keys, value_dim, value_heads);
    // Each key head serves value_heads / key_heads value heads in a row, as repeat_interleave() gives them, where
    // ggml_gated_delta_net() would take key head i % key_heads for value head i.
    const int64_t groups = value_heads / key_heads;
    if (groups > 1) {
        const auto interleave = [&](ggml_tensor * t) {
            return ggml_reshape_3d(c, ggml_repeat_4d(c, ggml_reshape_4d(c, t, key_dim, 1, key_heads, n), key_dim, groups, key_heads, n),
                                   key_dim, value_heads, n);
        };
        q = interleave(q);
        k = interleave(k);
    }
    ggml_tensor * beta = ggml_reshape_3d(c, ggml_sigmoid(c, mul_mat(c, model.tensor(p + "ssm_in_b"), x)), 1, value_heads, n);
    ggml_tensor * a = ggml_softplus(c, ggml_add(c, mul_mat(c, model.tensor(p + "ssm_in_a"), x), model.tensor(p + "ssm_dt_bias")));
    ggml_tensor * decay = ggml_mul(c, a, ggml_scale(c, ggml_exp(c, model.tensor(p + "ssm_a_log")), -1.0f));
    decay = ggml_reshape_3d(c, decay, 1, value_heads, n);

    // ggml_gated_delta_net() scales the queries by 1/sqrt(value dim), which is the key dim, as the official rule does.
    ggml_tensor * out = ggml_gated_delta_net(c, q, k, v, decay, beta, state, 1);
    const size_t outputs = (size_t) value_dim * value_heads * n;
    ggml_tensor * core = ggml_view_3d(c, out, value_dim, value_heads, n, (size_t) value_dim * sizeof(float),
                                      (size_t) value_dim * value_heads * sizeof(float), 0);
    g.copy(ggml_view_3d(c, out, key_dim, value_dim, value_heads, state->nb[1], state->nb[2], outputs * sizeof(float)), state);
    ggml_tensor * z = ggml_reshape_3d(c, mul_mat(c, model.tensor(p + "ssm_in_z"), x), value_dim, value_heads, n);
    core = ggml_mul(c, ggml_mul(c, ggml_rms_norm(c, contiguous(core), eps), model.tensor(p + "ssm_norm")), ggml_silu(c, z));
    return mul_mat(c, model.tensor(p + "ssm_out"), ggml_reshape_2d(c, core, (int64_t) value_heads * value_dim, n));
}
