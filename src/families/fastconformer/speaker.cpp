#include "speaker.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <limits>
#include <memory>
#include <numeric>
#include <string>

#include "error.h"

namespace fastconformer {

namespace {

constexpr size_t kF32Size = sizeof(float);

/** A tensor that the layout stores in F32, as doubles. */
std::vector<double> read_tensor(const ModelFile & m, const std::string & name) {
    ggml_tensor * t = m.tensor(name);
    std::vector<float> f((size_t) ggml_nelements(t));
    ggml_backend_tensor_get(t, f.data(), 0, ggml_nbytes(t));
    return std::vector<double>(f.begin(), f.end());
}

/**
 * The depthwise convolution of `x` [channels, width, height] by `kernel` [kw, kh, 1, channels], [channels, width',
 * height']: ggml_conv_2d_dw_direct() on the channel-fastest layout, which its result keeps, with the kernel's taps
 * channel-fastest as well, as the CPU asserts and Vulkan's shader reads them without looking at the strides.
 */
ggml_tensor * depthwise(ggml_context * ctx, ggml_tensor * x, ggml_tensor * kernel, int pad_w, int pad_h) {
    kernel = ggml_permute(ctx, ggml_cont(ctx, ggml_permute(ctx, kernel, 2, 3, 1, 0)), 3, 2, 0, 1);
    ggml_tensor * y = ggml_conv_2d_dw_direct(ctx, kernel, ggml_permute(ctx, x, 2, 0, 1, 3), 1, 1, pad_w, pad_h, 1, 1);
    return ggml_permute(ctx, y, 1, 2, 0, 3);
}

}  // namespace

Speaker::Speaker(const ModelFile & m, ggml_backend_t backend)
    : m_(m),
      backend_(backend),
      min_samples_(m.u32("fastconformer.speaker.min_samples")),
      max_samples_(m.u32("fastconformer.speaker.max_samples")),
      n_fft_(m.size("fastconformer.speaker.frontend.n_fft")),
      hop_(m.size("fastconformer.speaker.frontend.hop_length")),
      window_((int) m.width("spk.frontend.window", 0)),
      bins_((int) m.width("spk.frontend.filterbank", 0)),
      mels_((int) m.width("spk.frontend.filterbank", 1)),
      channels_((int) m.width("spk.stem.weight", 3)),
      heads_(m.size("fastconformer.speaker.num_heads")),
      groups_(m.size("fastconformer.speaker.group_norm_groups")),
      dim_((int) m.width("spk.out.weight", 1)),
      width_((int64_t) channels_ * mels_),
      time_stride_(1),
      preemphasis_(m.f32("fastconformer.speaker.frontend.preemphasis")),
      eps_(m.f32("fastconformer.speaker.frontend.eps")),
      norm_guard_(m.f32("fastconformer.speaker.norm_guard")),
      layer_norm_eps_(m.f32("fastconformer.speaker.layer_norm_eps")),
      group_norm_eps_(m.f32("fastconformer.speaker.group_norm_eps")),
      pool_std_guard_(m.f32("fastconformer.speaker.pool_std_guard")),
      kernels_(m.i32_array("fastconformer.speaker.tcm_kernels")),
      window_values_(read_tensor(m, "spk.frontend.window")),
      filterbank_(read_tensor(m, "spk.frontend.filterbank")),
      fft_(n_fft_) {
    const std::vector<int32_t> freq_strides = m.i32_array("fastconformer.speaker.freq_strides");
    const std::vector<int32_t> time_strides = m.i32_array("fastconformer.speaker.time_strides");
    const std::vector<int32_t> blocks = m.i32_array("fastconformer.speaker.blocks");
    int64_t c = channels_, f = mels_;
    for (size_t i = 0; i < blocks.size(); i++) {
        const std::string s = "spk.stage." + std::to_string(i) + ".";
        time_stride_ *= time_strides[i];
        Stage st;
        st.channels_in = c;
        st.freqs_in = f;
        st.expanded = m.width(s + "down.bias", 0);
        // compress_tconvs: the strided convolution has as many groups as its inputs and outputs have in common.
        st.groups = std::gcd(c, st.expanded);
        st.freq_stride = freq_strides[i];
        st.time_stride = time_stride_;
        st.channels = c *= freq_strides[i];
        st.freqs = f /= freq_strides[i];
        st.hidden = m.width(s + "red.weight", 1);
        st.blocks = blocks[i];
        stages_.push_back(st);
    }
}

void Speaker::check_length(size_t samples, const std::string & input) const {
    if (samples >= min_samples_ && samples <= max_samples_) return;
    const double rate = m_.u32("speech.sample_rate");
    char message[256];
    std::snprintf(message, sizeof message, "an enrollment of %.6g s is %s than the speaker network takes: give %g to %g s of the speaker's voice alone",
                  samples / rate, samples < min_samples_ ? "shorter" : "longer", min_samples_ / rate, max_samples_ / rate);
    throw Error(Fault::OutOfRange, message, input);
}

int64_t Speaker::frames(size_t samples) const {
    // SpectralFeaturesTF's conv1d pads hop_length / 2 zeros on either side.
    return ((int64_t) samples + 2 * (hop_ / 2) - window_) / hop_ + 1;
}

std::vector<float> Speaker::features(const std::vector<float> & samples) const {
    check_length(samples.size(), "audio");
    const int64_t n = (int64_t) samples.size();
    // NormalizeAudio: zero mean and unit standard deviation (the biased one), with eps added to it.
    double mean = 0, var = 0;
    for (float x : samples) mean += x;
    mean /= (double) n;
    for (float x : samples) var += (x - mean) * (x - mean);
    const double scale = 1 / (std::sqrt(var / (double) n) + eps_);
    std::vector<double> x((size_t) n);
    for (int64_t i = 0; i < n; i++) x[(size_t) i] = (samples[(size_t) i] - mean) * scale;
    // PreEmphasis pads the signal with its second sample reflected before the first.
    std::vector<double> y((size_t) n);
    y[0] = x[0] - preemphasis_ * x[1];
    for (int64_t i = 1; i < n; i++) y[(size_t) i] = x[(size_t) i] - preemphasis_ * x[(size_t) i - 1];

    const int64_t count = frames(samples.size()), pad = hop_ / 2;
    const double floor = eps_, ceiling = 1.0 / eps_;
    std::vector<double> frame((size_t) n_fft_, 0.0), power((size_t) bins_);
    std::vector<std::complex<double>> spectrum((size_t) n_fft_ / 2 + 1);
    std::vector<double> mel((size_t) (count * mels_));
    for (int64_t t = 0; t < count; t++) {
        const int64_t start = t * hop_ - pad;
        for (int64_t k = 0; k < window_; k++) {
            const int64_t i = start + k;
            frame[(size_t) k] = i >= 0 && i < n ? y[(size_t) i] * window_values_[(size_t) k] : 0.0;
        }
        fft_.transform(frame.data(), spectrum.data());
        for (int k = 0; k < bins_; k++) power[(size_t) k] = std::min(std::max(std::norm(spectrum[(size_t) k]), floor), ceiling);
        for (int j = 0; j < mels_; j++) {
            double sum = 0;
            for (int k = 0; k < bins_; k++) sum += filterbank_[(size_t) j * bins_ + k] * power[(size_t) k];
            mel[(size_t) (t * mels_ + j)] = std::log(std::min(std::max(sum, floor), ceiling) + eps_);
        }
    }
    // TFMelBanks takes each mel bin less its mean over the frames.
    std::vector<float> out(mel.size());
    for (int j = 0; j < mels_; j++) {
        double sum = 0;
        for (int64_t t = 0; t < count; t++) sum += mel[(size_t) (t * mels_ + j)];
        const double average = sum / (double) count;
        for (int64_t t = 0; t < count; t++) out[(size_t) (t * mels_ + j)] = (float) (mel[(size_t) (t * mels_ + j)] - average);
    }
    return out;
}

ggml_tensor * Speaker::mix(ggml_context * ctx, const std::vector<ggml_tensor *> & maps, ggml_tensor * weights) const {
    ggml_tensor * sum = nullptr;
    for (size_t n = 0; n < maps.size(); n++) {
        ggml_tensor * w = ggml_view_2d(ctx, weights, width_, 1, weights->nb[1], n * weights->nb[1]);
        ggml_tensor * term = ggml_mul(ctx, maps[n], w);
        sum = sum ? ggml_add(ctx, sum, term) : term;
    }
    return sum;
}

ggml_tensor * Speaker::group_norm(ggml_context * ctx, ggml_tensor * x, const std::string & name) const {
    // ggml_group_norm() normalizes over ne0 and ne1 within each group of ne2: the group's channels and the frames.
    const int64_t frames = x->ne[1], per = width_ / groups_;
    ggml_tensor * y = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_3d(ctx, x, per, groups_, frames), 0, 2, 1, 3));
    y = ggml_group_norm(ctx, y, groups_, group_norm_eps_);
    y = ggml_reshape_2d(ctx, ggml_cont(ctx, ggml_permute(ctx, y, 0, 2, 1, 3)), width_, frames);
    return ggml_add(ctx, ggml_mul(ctx, y, m_.tensor(name + ".weight")), m_.tensor(name + ".bias"));
}

ggml_tensor * Speaker::stem(ggml_context * ctx, ggml_tensor * features) const {
    const int64_t frames = features->ne[1];
    ggml_tensor * kernel = m_.tensor("spk.stem.weight");
    // Conv2d(1, C, 3, padding="same") as a product with the 3 by 3 patches of the features, which are the image's
    // width (the mels) and height (the frames).
    ggml_tensor * patches = ggml_im2col(ctx, kernel, ggml_reshape_4d(ctx, features, mels_, frames, 1, 1), 1, 1, 1, 1, 1, 1, true,
                                        GGML_TYPE_F32);
    const int64_t taps = kernel->ne[0] * kernel->ne[1];
    ggml_tensor * x = mul_mat(ctx, ggml_reshape_2d(ctx, kernel, taps, channels_), ggml_reshape_2d(ctx, patches, taps, mels_ * frames));
    x = ggml_add(ctx, x, m_.tensor("spk.stem.bias"));
    // LayerNorm over the channels of each frequency and frame (data_format channels_first).
    x = ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, x, layer_norm_eps_), m_.tensor("spk.stem_norm.weight")), m_.tensor("spk.stem_norm.bias"));
    return group_norm(ctx, ggml_reshape_2d(ctx, x, width_, frames), "spk.stem_gnorm");
}

ggml_tensor * Speaker::stride_conv(ggml_context * ctx, const Stage & s, const std::string & name, ggml_tensor * x, int64_t frames) const {
    const int64_t g = s.groups, in = s.channels_in / g, out = s.expanded / g, f = s.freqs_in;
    const int64_t f_out = f / s.freq_stride, t_out = frames / s.time_stride;
    // The input [in, groups, F, T] as [groups, in, F, T], so that each input of every group is a row of the views.
    x = in == 1 ? ggml_reshape_4d(ctx, x, g, 1, f, frames)
                : ggml_reshape_4d(ctx, ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_3d(ctx, x, in, g, f * frames), 1, 0, 2, 3)), g, in, f, frames);
    ggml_tensor * weight = m_.tensor(name + "down.weight");
    ggml_tensor * y = nullptr;
    for (int64_t k = 0; k < out; k++) {
        ggml_tensor * sum = nullptr;
        for (int64_t i = 0; i < s.freq_stride; i++) {
            for (int64_t j = 0; j < s.time_stride; j++) {
                for (int64_t c = 0; c < in; c++) {
                    // The tap (i, j) of every patch of input c of each group, [groups, F', T'].
                    ggml_tensor * v = ggml_view_3d(ctx, x, g, f_out, t_out, (size_t) (g * in * s.freq_stride) * kF32Size,
                                                   (size_t) (g * in * f * s.time_stride) * kF32Size, (size_t) (g * (c + in * (i + f * j))) * kF32Size);
                    const int64_t tap = i * s.time_stride + j;
                    ggml_tensor * w = ggml_view_1d(ctx, weight, g, (size_t) (((tap * in + c) * out + k) * g) * kF32Size);
                    ggml_tensor * term = ggml_mul(ctx, v, w);
                    sum = sum ? ggml_add(ctx, sum, term) : term;
                }
            }
        }
        // Output k of every group goes after outputs 0 to k - 1 of its group: channel group * out + k.
        sum = ggml_reshape_4d(ctx, sum, 1, g, f_out, t_out);
        y = y ? ggml_concat(ctx, y, sum, 0) : sum;
    }
    return ggml_add(ctx, ggml_reshape_3d(ctx, y, s.expanded, f_out, t_out), m_.tensor(name + "down.bias"));
}

ggml_tensor * Speaker::time_block(ggml_context * ctx, const Stage & s, const std::string & name, ggml_tensor * x) const {
    const int64_t frames = x->ne[1], hidden = s.hidden, head = hidden / heads_;
    auto linear = [&](const std::string & layer, ggml_tensor * in) {
        return ggml_add(ctx, mul_mat(ctx, m_.tensor(name + layer + ".weight"), in), m_.tensor(name + layer + ".bias"));
    };
    auto norm = [&](const std::string & layer, ggml_tensor * in) {
        return ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, in, layer_norm_eps_), m_.tensor(name + layer + ".weight")),
                        m_.tensor(name + layer + ".bias"));
    };
    ggml_tensor * h = norm("red_norm", linear("red", x));
    // The ConvNeXt-like blocks: a depthwise convolution with "same" padding and the batch norm folded into it, a GELU and
    // a pointwise convolution, around a residual.
    for (size_t j = 0; j < kernels_.size(); j++) {
        const std::string c = "conv." + std::to_string(j);
        ggml_tensor * kernel = ggml_reshape_4d(ctx, m_.tensor(name + c + ".dw.weight"), kernels_[j], 1, 1, hidden);
        ggml_tensor * d = ggml_reshape_2d(ctx, depthwise(ctx, ggml_reshape_3d(ctx, h, hidden, frames, 1), kernel, kernels_[j] / 2, 0), hidden, frames);
        d = ggml_gelu_erf(ctx, ggml_add(ctx, d, m_.tensor(name + c + ".dw.bias")));
        h = ggml_add(ctx, h, linear(c + ".pw", d));
    }
    // The transformer layer, with its norms after each residual: wav2vec 2.0's attention, which scales the product of
    // the queries and keys, and a feed-forward with gelu_new.
    auto heads = [&](ggml_tensor * t) { return ggml_permute(ctx, ggml_reshape_3d(ctx, t, head, heads_, frames), 0, 2, 1, 3); };
    ggml_tensor * q = heads(linear("attn_q", h)), * k = heads(linear("attn_k", h));
    ggml_tensor * v = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_3d(ctx, linear("attn_v", h), head, heads_, frames), 1, 2, 0, 3));
    ggml_tensor * weights = ggml_soft_max_ext(ctx, mul_mat(ctx, k, q), nullptr, 1.0f / std::sqrt((float) head), 0.0f);
    ggml_tensor * a = ggml_cont(ctx, ggml_permute(ctx, mul_mat(ctx, v, weights), 0, 2, 1, 3));
    h = norm("attn_norm", ggml_add(ctx, h, linear("attn_out", ggml_reshape_2d(ctx, a, hidden, frames))));
    h = norm("ff_norm", ggml_add(ctx, h, linear("ff_down", gelu_tanh(ctx, linear("ff_up", h)))));
    return ggml_add(ctx, x, linear("exp", h));
}

ggml_tensor * Speaker::stage(ggml_context * ctx, int index, const std::vector<ggml_tensor *> & maps, SpeakerStageParts * parts) const {
    const Stage & s = stages_[(size_t) index];
    const std::string name = "spk.stage." + std::to_string(index) + ".";
    const int64_t frames = maps[0]->ne[1], t_out = frames / s.time_stride, area = s.freqs * t_out;
    ggml_tensor * x = mix(ctx, maps, m_.tensor(name + "mix"));
    x = stride_conv(ctx, s, name, ggml_reshape_3d(ctx, x, s.channels_in, s.freqs_in, frames), frames);
    // The residual blocks: a depthwise and a pointwise convolution, a ReLU and a batch norm, a depthwise and a pointwise
    // convolution with the batch norm folded into it, the residual and a ReLU.
    for (int b = 0; b < s.blocks; b++) {
        const std::string r = name + "blk." + std::to_string(b) + ".";
        ggml_tensor * h = ggml_reshape_2d(ctx, depthwise(ctx, x, m_.tensor(r + "dw1.weight"), 1, 1), s.expanded, area);
        h = ggml_relu(ctx, ggml_add(ctx, mul_mat(ctx, m_.tensor(r + "pw1.weight"), h), m_.tensor(r + "pw1.bias")));
        h = ggml_add(ctx, ggml_mul(ctx, h, m_.tensor(r + "bn1.scale")), m_.tensor(r + "bn1.shift"));
        h = depthwise(ctx, ggml_reshape_3d(ctx, h, s.expanded, s.freqs, t_out), m_.tensor(r + "dw2.weight"), 1, 1);
        h = ggml_add(ctx, mul_mat(ctx, m_.tensor(r + "pw2.weight"), ggml_reshape_2d(ctx, h, s.expanded, area)), m_.tensor(r + "pw2.bias"));
        x = ggml_relu(ctx, ggml_add(ctx, ggml_reshape_3d(ctx, h, s.expanded, s.freqs, t_out), x));
    }
    x = ggml_reshape_2d(ctx, x, s.expanded, area);
    if (s.expanded != s.channels) x = ggml_add(ctx, mul_mat(ctx, m_.tensor(name + "proj.weight"), x), m_.tensor(name + "proj.bias"));
    x = ggml_reshape_2d(ctx, x, width_, t_out);
    if (parts) parts->conv = x;
    x = time_block(ctx, s, name, x);
    if (parts) parts->tcm = x;
    // The group norm of the nearest upsampling to every frame, which repeats each frame time_stride times, is the
    // upsampling of the group norm: the statistics of each group are those of the frames repeated.
    x = group_norm(ctx, x, name + "gnorm");
    if (s.time_stride == 1) return x;
    x = ggml_repeat_4d(ctx, ggml_reshape_3d(ctx, x, width_, 1, t_out), width_, s.time_stride, t_out, 1);
    return ggml_reshape_2d(ctx, x, width_, frames);
}

ggml_tensor * Speaker::aggregate(ggml_context * ctx, const std::vector<ggml_tensor *> & maps) const {
    return mix(ctx, maps, m_.tensor("spk.mix"));
}

ggml_tensor * Speaker::head(ggml_context * ctx, ggml_tensor * aggregated) const {
    const Stage & last = stages_.back();
    const int64_t frames = aggregated->ne[1], outputs = m_.width("spk.head.weight", 1);
    ggml_tensor * x = ggml_reshape_2d(ctx, aggregated, last.channels, last.freqs * frames);
    x = ggml_add(ctx, mul_mat(ctx, m_.tensor("spk.head.weight"), x), m_.tensor("spk.head.bias"));
    // [outputs, F', frames] flattened as the pooling reshapes it, the frequencies of each output together.
    x = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_3d(ctx, x, outputs, last.freqs, frames), 1, 0, 2, 3));
    return ggml_reshape_2d(ctx, x, outputs * last.freqs, frames);
}

ggml_tensor * Speaker::pool(ggml_context * ctx, ggml_tensor * head) const {
    const int64_t width = head->ne[0], frames = head->ne[1];
    // The frames along ne0, [frames, width], for the statistics over them.
    ggml_tensor * xt = ggml_cont(ctx, ggml_transpose(ctx, head));
    // The global context: each channel's mean and its standard deviation (torch.var(), unbiased) over the frames.
    ggml_tensor * mean = ggml_mean(ctx, xt);
    ggml_tensor * var = ggml_sum_rows(ctx, ggml_sqr(ctx, ggml_sub(ctx, xt, mean)));
    ggml_tensor * std = ggml_sqrt(ctx, ggml_scale_bias(ctx, var, 1.0f / (float) (frames - 1), pool_std_guard_));
    auto spread = [&](ggml_tensor * t) { return ggml_repeat_4d(ctx, ggml_reshape_2d(ctx, t, width, 1), width, frames, 1, 1); };
    ggml_tensor * context = ggml_concat(ctx, ggml_concat(ctx, head, spread(mean), 0), spread(std), 0);
    ggml_tensor * alpha = ggml_tanh(ctx, ggml_add(ctx, mul_mat(ctx, m_.tensor("spk.pool.att1.weight"), context), m_.tensor("spk.pool.att1.bias")));
    alpha = ggml_add(ctx, mul_mat(ctx, m_.tensor("spk.pool.att2.weight"), alpha), m_.tensor("spk.pool.att2.bias"));
    // The attention over the frames of each channel, and the weighted mean and standard deviation.
    alpha = ggml_soft_max(ctx, ggml_cont(ctx, ggml_transpose(ctx, alpha)));
    ggml_tensor * mu = ggml_sum_rows(ctx, ggml_mul(ctx, alpha, xt));
    ggml_tensor * second = ggml_sum_rows(ctx, ggml_mul(ctx, alpha, ggml_sqr(ctx, xt)));
    ggml_tensor * sigma = ggml_sqrt(ctx, ggml_clamp(ctx, ggml_sub(ctx, second, ggml_sqr(ctx, mu)), pool_std_guard_, std::numeric_limits<float>::max()));
    return ggml_concat(ctx, ggml_reshape_1d(ctx, mu, width), ggml_reshape_1d(ctx, sigma, width), 0);
}

ggml_tensor * Speaker::embedding(ggml_context * ctx, ggml_tensor * pooled) const {
    return ggml_add(ctx, mul_mat(ctx, m_.tensor("spk.out.weight"), pooled), m_.tensor("spk.out.bias"));
}

ggml_tensor * Speaker::voiceprint(ggml_context * ctx, ggml_tensor * embedding) const {
    return ggml_l2_norm(ctx, embedding, norm_guard_);
}

ggml_tensor * Speaker::build(Graph & g, const std::vector<float> & features, int64_t frames) const {
    const int64_t used = kept(frames);
    ggml_context * ctx = g.ctx();
    ggml_tensor * input = g.input(std::vector<float>(features.begin(), features.begin() + used * mels_), mels_, used);
    std::vector<ggml_tensor *> maps = {stem(ctx, input)};
    for (int i = 0; i < stages(); i++) maps.push_back(stage(ctx, i, maps));
    return voiceprint(ctx, embedding(ctx, pool(ctx, head(ctx, aggregate(ctx, maps)))));
}

std::vector<float> Speaker::embed(const std::vector<float> & samples) const {
    const std::vector<float> f = features(samples);
    Graph g;
    ggml_tensor * out = build(g, f, frames(samples.size()));
    g.output(out);
    std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)> allocator(
        ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend_)), ggml_gallocr_free);
    if (!allocator) throw Error(Fault::OutOfMemory, "cannot create the speaker network's allocator");
    g.compute(backend_, allocator.get());
    return Graph::read(out);
}

}  // namespace fastconformer
