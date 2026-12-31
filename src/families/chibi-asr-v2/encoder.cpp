#include "encoder.h"

#include <algorithm>
#include <cmath>

#include "error.h"
#include "zipformer-parts.h"

namespace chibi_asr_v2 {

namespace {

/** The frames on either side that the ConvNeXt block's 7 by 7 convolution sees. */
constexpr int64_t kConvNextSide = 3;

/** The frames that hold `frames` frames at a rate `factor` times lower, the last of them perhaps in part. */
int64_t downsampled(int64_t frames, int64_t factor) {
    return (frames + factor - 1) / factor;
}

/**
 * `x` after the frames `left` along the time axis `dim`, the last of which take the place of `left` for the next chunk;
 * `x` alone where `left` is null.
 */
ggml_tensor * join(Graph & g, ggml_tensor * left, ggml_tensor * x, int dim) {
    if (!left) return x;
    ggml_tensor * joined = ggml_concat(g.ctx(), left, x, dim);
    const size_t past = (size_t) (joined->ne[dim] - left->ne[dim]) * joined->nb[dim];
    g.copy(ggml_view_3d(g.ctx(), joined, left->ne[0], left->ne[1], left->ne[2], joined->nb[1], joined->nb[2], past), left);
    return joined;
}

/** `count` rows of `x` [width, rows] from the row `first`. */
ggml_tensor * rows(ggml_context * ctx, ggml_tensor * x, int64_t first, int64_t count) {
    if (count == x->ne[1]) return x;
    return ggml_view_2d(ctx, x, x->ne[0], count, x->nb[1], (size_t) first * x->nb[1]);
}

/** The channels of `x` [width, t] from `first`, `heads` heads of `width`: [width, t, heads]. */
ggml_tensor * heads_of(ggml_context * ctx, ggml_tensor * x, int64_t first, int64_t width, int64_t heads) {
    ggml_tensor * h = ggml_view_3d(ctx, x, width, heads, x->ne[1], (size_t) width * x->nb[0], x->nb[1], (size_t) first * x->nb[0]);
    return ggml_cont(ctx, ggml_permute(ctx, h, 0, 2, 1, 3));
}

}  // namespace

EncoderCache::EncoderCache(const Encoder & e, ggml_backend_t backend) : ctx_(nullptr, ggml_free), buffer_(nullptr, ggml_backend_buffer_free) {
    size_t layers = 0;
    for (const Encoder::Stack & s : e.stacks_) layers += (size_t) s.layers;
    ctx_.reset(ggml_init({ggml_tensor_overhead() * (1 + layers * kModules), nullptr, true}));
    if (!ctx_) throw Error(Fault::OutOfMemory, "cannot create a ggml context");
    const ggml_tensor * dw = e.m_.tensor("emb.dw.weight");
    convnext = ggml_new_tensor_3d(ctx_.get(), GGML_TYPE_F32, dw->ne[3], zipformer::conv_bins(e.mels_), kConvNextSide);
    for (size_t s = 0; s < e.stacks_.size(); s++) {
        const Encoder::Stack & stack = e.stacks_[s];
        const int64_t past = e.left_ / stack.factor, heads = stack.heads;
        const int64_t nonlin = e.m_.tensor("stk." + std::to_string(s) + ".blk.0.nonlin_out.weight")->ne[0];
        stacks.emplace_back();
        for (int l = 0; l < stack.layers; l++) {
            const auto frames = [&](int64_t width, int64_t count) { return ggml_new_tensor_2d(ctx_.get(), GGML_TYPE_F32, width, count); };
            Layer layer;
            layer[Key] = frames(heads * e.query_, past);
            layer[Nonlin] = frames(nonlin, past);
            layer[Value1] = frames(heads * e.value_, past);
            layer[Value2] = frames(heads * e.value_, past);
            layer[Conv1] = frames(stack.width, stack.kernel / 2);
            layer[Conv2] = frames(stack.width, stack.kernel / 2);
            stacks.back().push_back(layer);
        }
    }
    buffer_.reset(ggml_backend_alloc_ctx_tensors(ctx_.get(), backend));
    if (!buffer_) throw Error(Fault::OutOfMemory, std::string("the memory of ") + ggml_backend_name(backend) + " cannot hold what a stream keeps");
    clear();
}

void EncoderCache::clear() {
    ggml_backend_buffer_clear(buffer_.get(), 0);
}

Encoder::Encoder(const ModelFile & m)
    : m_(m),
      swoosh_l_(m.f32_array("chibi-asr-v2.encoder.swoosh_l")),
      swoosh_r_(m.f32_array("chibi-asr-v2.encoder.swoosh_r")),
      output_downsample_(Graph::read(m.tensor("out.downsample"))),
      embed_scale_(Graph::read(m.tensor("emb.norm.scale"))[0]),
      query_((int) m.u32("chibi-asr-v2.encoder.query_width")),
      value_((int) m.u32("chibi-asr-v2.encoder.value_width")),
      pos_((int) m.u32("chibi-asr-v2.encoder.pos_width")),
      encoding_((int) m.tensor("stk.0.blk.0.attn_pos.weight")->ne[0]),
      joint_((int) m.tensor("enc.proj.weight")->ne[1]),
      mels_((int) m.tensor("fe.mean")->ne[0]),
      chunk_(m.u32("chibi-asr-v2.streaming.chunk_frames")),
      left_(m.u32("chibi-asr-v2.streaming.left_frames")) {
    const std::vector<int32_t> factors = m.i32_array("chibi-asr-v2.encoder.stack_factors"), layers = m.i32_array("chibi-asr-v2.encoder.stack_layers");
    const std::vector<int32_t> heads = m.i32_array("chibi-asr-v2.encoder.stack_heads"), kernels = m.i32_array("chibi-asr-v2.encoder.stack_kernels");
    for (size_t s = 0; s < factors.size(); s++) {
        const std::string k = "stk." + std::to_string(s) + ".";
        Stack stack{m.tensor(k + "blk.0.norm.bias")->ne[0], factors[s], layers[s], heads[s], kernels[s], {}, {}};
        if (stack.factor > 1) stack.downsample = Graph::read(m.tensor(k + "downsample"));
        for (int l = 0; l < stack.layers; l++) stack.scales.push_back(Graph::read(m.tensor(k + "blk." + std::to_string(l) + ".norm.scale"))[0]);
        stacks_.push_back(std::move(stack));
    }
}

int64_t Encoder::chunk_features() const {
    // Two frames of features give one of the convolutions, whose three layers see 7 more, and the ConvNeXt block sees
    // kConvNextSide of its frames ahead.
    return 2 * (chunk_ + kConvNextSide) + 7;
}

int64_t Encoder::output_frames(int64_t frames) const {
    return downsampled(zipformer::conv_frames(frames), (int64_t) output_downsample_.size());
}

ggml_tensor * Encoder::swoosh(ggml_context * ctx, ggml_tensor * x, const std::vector<float> & c) {
    ggml_tensor * soft = ggml_softplus(ctx, ggml_scale_bias(ctx, x, 1.0f, -c[0]));
    return ggml_sub(ctx, soft, ggml_scale_bias(ctx, x, c[1], c[2]));
}

ggml_tensor * Encoder::linear(ggml_context * ctx, ggml_tensor * x, const std::string & name) const {
    return ggml_add(ctx, mul_mat(ctx, m_.tensor(name + ".weight"), x), m_.tensor(name + ".bias"));
}

ggml_tensor * Encoder::bias_norm(ggml_context * ctx, ggml_tensor * x, const std::string & name, float scale) const {
    ggml_tensor * square = ggml_mean(ctx, ggml_sqr(ctx, ggml_sub(ctx, x, m_.tensor(name + ".bias"))));
    return ggml_scale(ctx, ggml_div(ctx, x, ggml_sqrt(ctx, square)), scale);
}

ggml_tensor * Encoder::bypass(ggml_context * ctx, ggml_tensor * before, ggml_tensor * after, const std::string & name) const {
    return ggml_add(ctx, before, ggml_mul(ctx, ggml_sub(ctx, after, before), m_.tensor(name)));
}

ggml_tensor * Encoder::feed_forward(ggml_context * ctx, ggml_tensor * x, const std::string & name) const {
    return linear(ctx, swoosh(ctx, linear(ctx, x, name + "_up"), swoosh_l_), name + "_down");
}

ggml_tensor * Encoder::embed(Graph & g, ggml_tensor * features, ggml_tensor * left) const {
    ggml_context * ctx = g.ctx();
    ggml_tensor * x = zipformer::convolutions(ctx, m_, "emb.", features, [&](ggml_context * c, ggml_tensor * y) { return swoosh(c, y, swoosh_r_); });
    const int64_t c = x->ne[0], bins = x->ne[1], n = left ? x->ne[2] - kConvNextSide : x->ne[2];
    ggml_tensor * heard = x;
    if (left) {
        // The chunk's frames after those before it, and then the ones ahead, which are the next chunk's to keep.
        ggml_tensor * ahead = ggml_view_3d(ctx, x, c, bins, kConvNextSide, x->nb[1], x->nb[2], (size_t) n * x->nb[2]);
        x = ggml_view_3d(ctx, x, c, bins, n, x->nb[1], x->nb[2], 0);
        heard = ggml_concat(ctx, join(g, left, x, 2), ahead, 2);
    }
    ggml_tensor * kernel = zipformer::channels_fastest(ctx, m_.tensor("emb.dw.weight"));
    ggml_tensor * y = zipformer::depthwise(ctx, heard, kernel, (int) kConvNextSide, left ? 0 : (int) kConvNextSide);
    y = ggml_add(ctx, ggml_reshape_2d(ctx, y, c, bins * n), m_.tensor("emb.dw.bias"));
    y = linear(ctx, swoosh(ctx, linear(ctx, y, "emb.pw1"), swoosh_l_), "emb.pw2");
    x = ggml_add(ctx, x, ggml_reshape_3d(ctx, y, c, bins, n));
    // Each frame's channels and mel bins, the bins fastest.
    x = ggml_reshape_2d(ctx, ggml_cont(ctx, ggml_permute(ctx, x, 1, 0, 2, 3)), bins * c, n);
    return bias_norm(ctx, linear(ctx, x, "emb.out"), "emb.norm", embed_scale_);
}

ggml_tensor * Encoder::positions(Graph & g, int64_t first, int64_t last) const {
    // CompactRelPositionalEncoding of a distance x, in float32 as the package computes it: the cosine and the sine of the
    // multiples of an angle that grows with log(|x|), the last sine's place taken by a bias.
    const float squeeze = std::sqrt((float) encoding_), log_squeeze = std::log(squeeze), scale = (float) (encoding_ / (2 * 3.14159265358979323846));
    std::vector<float> values;
    values.reserve((size_t) ((last - first + 1) * encoding_));
    for (int64_t x = first; x <= last; x++) {
        const float sign = x > 0 ? 1.0f : x < 0 ? -1.0f : 0.0f;
        const float angle = std::atan(squeeze * sign * (std::log(std::fabs((float) x) + squeeze) - log_squeeze) / scale);
        for (int k = 1; k <= encoding_ / 2; k++) {
            values.push_back(std::cos(angle * (float) k));
            values.push_back(std::sin(angle * (float) k));
        }
        values.back() = 1.0f;
    }
    return g.input(values, encoding_, last - first + 1);
}

ggml_tensor * Encoder::convolution(Graph & g, ggml_tensor * x, int64_t heard, ggml_tensor * left, int kernel, const std::string & name) const {
    ggml_context * ctx = g.ctx();
    const int64_t d = x->ne[0], t = x->ne[1], side = kernel / 2;
    ggml_tensor * in = linear(ctx, x, name + "in");
    ggml_tensor * value = ggml_view_2d(ctx, in, d, t, in->nb[1], 0), * gate = ggml_view_2d(ctx, in, d, t, in->nb[1], (size_t) d * in->nb[0]);
    x = ggml_mul(ctx, value, ggml_sigmoid(ctx, gate));
    if (heard < t) x = ggml_concat(ctx, rows(ctx, x, 0, heard), g.zeros(d, t - heard), 1);
    // Both convolutions run along the height axis, along which the CPU shares the work between its threads.
    const auto depthwise = [&](ggml_tensor * frames, const std::string & conv, int pad) {
        ggml_tensor * w = m_.tensor(name + conv + ".weight");
        ggml_tensor * y = zipformer::depthwise(ctx, ggml_reshape_3d(ctx, frames, d, 1, frames->ne[1]), ggml_reshape_4d(ctx, w, d, 1, 1, w->ne[1]), 0, pad);
        return ggml_add(ctx, ggml_reshape_2d(ctx, y, d, t), m_.tensor(name + conv + ".bias"));
    };
    ggml_tensor * causal = depthwise(left ? join(g, left, x, 1) : ggml_concat(ctx, g.zeros(d, side), x, 1), "causal", 0);
    ggml_tensor * within = depthwise(x, "chunk", (int) side);
    // The scale of a frame: 1, its distance from the chunk's first frame's in `first`, and from the last's in `last`.
    ggml_tensor * first = m_.tensor(name + "first"), * last = m_.tensor(name + "last");
    if (t <= kernel) {
        first = rows(ctx, first, 0, t);
        last = rows(ctx, last, kernel - t, t);
    } else {
        ggml_tensor * rest = g.zeros(d, t - kernel);
        first = ggml_concat(ctx, first, rest, 1);
        last = ggml_concat(ctx, rest, last, 1);
    }
    ggml_tensor * y = ggml_add(ctx, causal, ggml_add(ctx, within, ggml_mul(ctx, within, ggml_add(ctx, first, last))));
    return linear(ctx, swoosh(ctx, y, swoosh_r_), name + "out");
}

ggml_tensor * Encoder::layer(Graph & g, ggml_tensor * x, int64_t heard, ggml_tensor * offsets, ggml_tensor * mask, const EncoderCache::Layer * left,
                             const Stack & stack, float scale, const std::string & name) const {
    ggml_context * ctx = g.ctx();
    const int64_t t = x->ne[1], heads = stack.heads;
    const auto past = [&](EncoderCache::Module module) { return left ? (*left)[module] : nullptr; };
    ggml_tensor * before = x;

    // The weights [s, t, heads] over the s frames of the past and the chunk. The padding is no source, which is what a
    // score of -inf before the softmax makes of it in the package.
    ggml_tensor * qkp = linear(ctx, x, name + "attn_qkp");
    ggml_tensor * k = join(g, past(EncoderCache::Key), ggml_cont(ctx, ggml_view_2d(ctx, qkp, heads * query_, heard, qkp->nb[1], (size_t) (heads * query_) * qkp->nb[0])), 1);
    const int64_t s = k->ne[1];
    ggml_tensor * scores = mul_mat(ctx, heads_of(ctx, k, 0, query_, heads), heads_of(ctx, qkp, 0, query_, heads));
    ggml_tensor * by_offset = mul_mat(ctx, heads_of(ctx, mul_mat(ctx, m_.tensor(name + "attn_pos.weight"), offsets), 0, pos_, heads),
                                      heads_of(ctx, qkp, 2 * heads * query_, pos_, heads));
    // Its row t' holds the scores of the distances from that of the first source to the last target up: those of the s
    // sources of the target t' start t - 1 - t' along, so that each row starts one earlier than the one before.
    const size_t row = by_offset->nb[1] - (t > 1 ? by_offset->nb[0] : 0);
    ggml_tensor * shifted = ggml_view_3d(ctx, by_offset, s, t, heads, row, by_offset->nb[2], (size_t) (t - 1) * by_offset->nb[0]);
    ggml_tensor * weights = ggml_soft_max_ext(ctx, ggml_add(ctx, scores, shifted), mask, 1.0f, 0.0f);

    const auto attention = [&](ggml_tensor * y, EncoderCache::Module module, const std::string & n) {
        ggml_tensor * v = join(g, past(module), linear(ctx, rows(ctx, y, 0, heard), n + "_v"), 1);
        v = ggml_view_3d(ctx, v, value_, heads, s, (size_t) value_ * v->nb[0], v->nb[1], 0);
        ggml_tensor * o = mul_mat(ctx, ggml_cont(ctx, ggml_permute(ctx, v, 1, 2, 0, 3)), weights);
        o = ggml_reshape_2d(ctx, ggml_cont(ctx, ggml_permute(ctx, o, 0, 2, 1, 3)), value_ * heads, t);
        return linear(ctx, o, n + "_out");
    };
    const auto nonlinear_attention = [&](ggml_tensor * y) {
        ggml_tensor * in = linear(ctx, y, name + "nonlin_in");
        const int64_t w = in->ne[0] / 3;
        const auto part = [&](int64_t i, int64_t frames) { return ggml_view_2d(ctx, in, w, frames, in->nb[1], (size_t) (i * w) * in->nb[0]); };
        ggml_tensor * v = join(g, past(EncoderCache::Nonlin), ggml_mul(ctx, part(1, heard), ggml_tanh(ctx, part(0, heard))), 1);
        ggml_tensor * o = mul_mat(ctx, ggml_cont(ctx, ggml_transpose(ctx, v)), ggml_view_2d(ctx, weights, s, t, weights->nb[1], 0));
        return linear(ctx, ggml_mul(ctx, o, part(2, t)), name + "nonlin_out");
    };

    x = ggml_add(ctx, x, feed_forward(ctx, x, name + "ffn1"));
    x = ggml_add(ctx, x, nonlinear_attention(x));
    x = ggml_add(ctx, x, attention(x, EncoderCache::Value1, name + "attn1"));
    x = ggml_add(ctx, x, convolution(g, x, heard, past(EncoderCache::Conv1), stack.kernel, name + "conv1_"));
    x = ggml_add(ctx, x, feed_forward(ctx, x, name + "ffn2"));
    x = bypass(ctx, before, x, name + "bypass_mid");
    x = ggml_add(ctx, x, attention(x, EncoderCache::Value2, name + "attn2"));
    x = ggml_add(ctx, x, convolution(g, x, heard, past(EncoderCache::Conv2), stack.kernel, name + "conv2_"));
    x = ggml_add(ctx, x, feed_forward(ctx, x, name + "ffn3"));
    return bypass(ctx, before, bias_norm(ctx, x, name + "norm", scale), name + "bypass");
}

ggml_tensor * Encoder::stacks(Graph & g, ggml_tensor * x, int64_t heard, const std::vector<ggml_tensor *> * masks, const EncoderCache * cache,
                              EncoderStages * stages) const {
    ggml_context * ctx = g.ctx();
    const int64_t t = x->ne[1];
    if (stages) stages->embed = rows(ctx, x, 0, heard);
    for (size_t s = 0; s < stacks_.size(); s++) {
        const Stack & stack = stacks_[s];
        const std::string k = "stk." + std::to_string(s) + ".";
        ggml_tensor * in = zipformer::fit_width(ctx, x, stack.width);
        ggml_tensor * y = stack.factor > 1 ? zipformer::downsample(ctx, in, stack.downsample) : in;
        // A frame of the stack's rate is the audio's when the first of those it holds is.
        const int64_t frames = y->ne[1], stack_heard = downsampled(heard, stack.factor), past = cache ? left_ / stack.factor : 0;
        ggml_tensor * offsets = positions(g, 1 - past - frames, stack_heard - 1);
        for (int l = 0; l < stack.layers; l++) {
            y = layer(g, y, stack_heard, offsets, masks ? (*masks)[s] : nullptr, cache ? &cache->stacks[s][(size_t) l] : nullptr, stack, stack.scales[(size_t) l],
                      k + "blk." + std::to_string(l) + ".");
        }
        x = stack.factor > 1 ? bypass(ctx, in, zipformer::upsample(ctx, y, stack.factor, t), k + "combiner") : y;
        if (stages) stages->stacks.push_back(rows(ctx, x, 0, heard));
    }
    x = rows(ctx, zipformer::downsample(ctx, x, output_downsample_), 0, downsampled(heard, (int64_t) output_downsample_.size()));
    if (stages) stages->out = x;
    return project(ctx, x);
}

ggml_tensor * Encoder::whole(Graph & g, const std::vector<float> & features, int64_t frames, int64_t padding, EncoderStages * stages) const {
    return stacks(g, embed(g, g.input(features, mels_, frames), nullptr), zipformer::conv_frames(frames - padding), nullptr, nullptr, stages);
}

Encoder::Chunk Encoder::chunk(Graph & g, const EncoderCache & cache, EncoderStages * stages) const {
    Chunk c;
    c.features = g.input(std::vector<float>((size_t) (mels_ * chunk_features())), mels_, chunk_features());
    for (size_t s = 0; s < stacks_.size(); s++) {
        const int factor = stacks_[s].factor;
        const auto same = std::find_if(stacks_.begin(), stacks_.begin() + (ptrdiff_t) s, [&](const Stack & other) { return other.factor == factor; });
        const int64_t t = chunk_ / factor, seen = left_ / factor + t;
        c.masks.push_back(same != stacks_.begin() + (ptrdiff_t) s ? c.masks[(size_t) (same - stacks_.begin())]
                                                                  : g.input(std::vector<float>((size_t) (seen * t)), seen, t));
    }
    c.out = stacks(g, embed(g, c.features, cache.convnext), chunk_, &c.masks, &cache, stages);
    return c;
}

void Encoder::set(Graph & g, const Chunk & chunk, const std::vector<float> & features, int64_t index) const {
    g.set(chunk.features, features);
    // The past fills with the chunks before this one; once it is full the masks stay as they are.
    if (index * chunk_ > left_) return;
    for (size_t s = 0; s < stacks_.size(); s++) {
        const int64_t past = left_ / stacks_[s].factor, t = chunk_ / stacks_[s].factor, absent = past - std::min(past, index * t);
        std::vector<float> mask((size_t) ((past + t) * t), 0.0f);
        for (int64_t row = 0; row < t; row++) std::fill_n(mask.begin() + (ptrdiff_t) (row * (past + t)), absent, -INFINITY);
        g.set(chunk.masks[s], mask);
    }
}

}  // namespace chibi_asr_v2
