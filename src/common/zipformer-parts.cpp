#include "zipformer-parts.h"

#include "graph.h"

namespace zipformer {

ggml_tensor * convolutions(ggml_context * ctx, const ModelFile & m, const std::string & prefix, ggml_tensor * features, const Activation & activation) {
    // Each is the product of its kernel with its input's im2col in float32, channel-fastest; ggml_conv_2d() rounds the
    // im2col to half precision, 54 dB from Kanaria's export after the first convolution.
    ggml_tensor * x = ggml_reshape_4d(ctx, features, features->ne[0], features->ne[1], 1, 1);
    for (int i = 0; i < 3; i++) {
        const std::string c = prefix + "conv" + std::to_string(i);
        ggml_tensor * w = m.tensor(c + ".weight");
        if (i > 0) x = ggml_cont(ctx, ggml_permute(ctx, x, 2, 0, 1, 3));
        ggml_tensor * cols = ggml_im2col(ctx, w, x, kConvStrides[i][0], kConvStrides[i][1], i == 0 ? 1 : 0, 0, 1, 1, true, GGML_TYPE_F32);
        x = mul_mat(ctx, ggml_reshape_2d(ctx, w, w->ne[0] * w->ne[1] * w->ne[2], w->ne[3]),
                    ggml_reshape_2d(ctx, cols, cols->ne[0], cols->ne[1] * cols->ne[2]));
        x = ggml_reshape_3d(ctx, activation(ctx, ggml_add(ctx, x, m.tensor(c + ".bias"))), w->ne[3], cols->ne[1], cols->ne[2]);
    }
    return x;
}

ggml_tensor * channels_fastest(ggml_context * ctx, ggml_tensor * kernel) {
    return ggml_cont(ctx, ggml_permute(ctx, kernel, 2, 3, 1, 0));
}

ggml_tensor * depthwise(ggml_context * ctx, ggml_tensor * x, ggml_tensor * kernel, int pad_w, int pad_h) {
    // ggml tells the layout by its strides, which must fall from the height to the width to the channels: the stride of a
    // width of 1, which nothing else reads, is made to lie between the other two.
    if (x->ne[1] == 1) x = ggml_view_3d(ctx, x, x->ne[0], 1, x->ne[2], 2 * x->nb[0], x->nb[2], 0);
    ggml_tensor * y = ggml_conv_2d_dw_direct(ctx, ggml_permute(ctx, kernel, 3, 2, 0, 1), ggml_permute(ctx, x, 2, 0, 1, 3), 1, 1, pad_w, pad_h, 1, 1);
    return ggml_permute(ctx, y, 1, 2, 0, 3);
}

ggml_tensor * fit_width(ggml_context * ctx, ggml_tensor * x, int64_t width) {
    if (width > x->ne[0]) return ggml_pad(ctx, x, (int) (width - x->ne[0]), 0, 0, 0);
    return ggml_cont(ctx, ggml_view_2d(ctx, x, width, x->ne[1], x->nb[1], 0));
}

ggml_tensor * downsample(ggml_context * ctx, ggml_tensor * x, const std::vector<float> & weights) {
    const int64_t f = (int64_t) weights.size(), d = x->ne[0], t = x->ne[1], out = (t + f - 1) / f;
    x = ggml_cont(ctx, x);
    if (out * f > t) {
        ggml_tensor * last = ggml_view_2d(ctx, x, d, 1, x->nb[1], (size_t) (t - 1) * x->nb[1]);
        x = ggml_concat(ctx, x, ggml_repeat(ctx, last, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d, out * f - t)), 1);
    }
    ggml_tensor * sum = nullptr;
    for (int64_t i = 0; i < f; i++) {
        ggml_tensor * frames = ggml_cont(ctx, ggml_view_2d(ctx, x, d, out, x->nb[1] * (size_t) f, x->nb[1] * (size_t) i));
        ggml_tensor * weighted = ggml_scale(ctx, frames, weights[(size_t) i]);
        sum = sum ? ggml_add(ctx, sum, weighted) : weighted;
    }
    return sum;
}

ggml_tensor * upsample(ggml_context * ctx, ggml_tensor * x, int factor, int64_t frames) {
    const int64_t d = x->ne[0], n = x->ne[1];
    ggml_tensor * repeated = ggml_repeat(ctx, ggml_reshape_3d(ctx, x, d, 1, n), ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d, factor, n));
    return ggml_view_2d(ctx, ggml_reshape_2d(ctx, repeated, d, factor * n), d, frames, (size_t) d * sizeof(float), 0);
}

}  // namespace zipformer
