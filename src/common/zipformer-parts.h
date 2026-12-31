#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "ggml.h"
#include "model-file.h"

/**
 * Parts of the encoders built on icefall's Zipformer that Kanaria's and chibi-asr-v2's share: the convolutions before the
 * stacks and the changes of rate and width between them. A stream of frames is [width, frames].
 */
namespace zipformer {

/**
 * The three convolutions of 3 by 3 before the stacks and each one's strides along the mel axis and the time axis. The
 * first pads the mel axis by 1 on either side; none pads the time axis.
 */
constexpr int kConvWidth = 3;
constexpr int kConvStrides[3][2] = {{1, 1}, {2, 2}, {2, 1}};

/** The frames the convolutions leave of `frames` feature frames, 0 where they leave none. */
constexpr int64_t conv_frames(int64_t frames) {
    for (const auto & strides : kConvStrides) {
        if (frames < kConvWidth) return 0;
        frames = (frames - kConvWidth) / strides[1] + 1;
    }
    return frames;
}

/** The bins the convolutions leave of `mels` mel bins, 0 or less where they leave none. */
constexpr int64_t conv_bins(int64_t mels) {
    return ((mels - kConvWidth) / 2 + 1 - kConvWidth) / 2 + 1;
}

/** An activation, which a family gives its convolutions. */
using Activation = std::function<ggml_tensor *(ggml_context * ctx, ggml_tensor * x)>;

/**
 * The three convolutions, each followed by `activation`, on `features` [mels, frames], [channels, conv_bins(mels),
 * conv_frames(frames)]: the tensors `prefix` and "conv0" to "conv2" of `m`.
 */
ggml_tensor * convolutions(ggml_context * ctx, const ModelFile & m, const std::string & prefix, ggml_tensor * features, const Activation & activation);

/** A depthwise kernel [kw, kh, 1, channels] with its channels fastest, [channels, 1, kw, kh], as depthwise() reads it. */
ggml_tensor * channels_fastest(ggml_context * ctx, ggml_tensor * kernel);

/**
 * The depthwise convolution of `x` [channels, width, height] by `kernel` [channels, 1, kw, kh], [channels, width',
 * height']: ggml_conv_2d_dw_direct() on the channel-fastest layout, which its result keeps, with the kernel's taps
 * channel-fastest as well, as the CPU asserts and Vulkan's shader reads them without looking at the strides. The CPU shares
 * the rows of the height between its threads, not the width.
 */
ggml_tensor * depthwise(ggml_context * ctx, ggml_tensor * x, ggml_tensor * kernel, int pad_w, int pad_h);

/** `x` at the width `width`: with zeros after its channels, or without the last of them. */
ggml_tensor * fit_width(ggml_context * ctx, ggml_tensor * x, int64_t width);

/** The weighted sum of each run of weights.size() frames of `x`, the last frame repeated to fill the last run. */
ggml_tensor * downsample(ggml_context * ctx, ggml_tensor * x, const std::vector<float> & weights);

/** Each frame of `x` repeated `factor` times, the first `frames` of them. */
ggml_tensor * upsample(ggml_context * ctx, ggml_tensor * x, int factor, int64_t frames);

}  // namespace zipformer
