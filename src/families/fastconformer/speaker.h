#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "fft.h"
#include "graph.h"
#include "model-file.h"

namespace fastconformer {

/** The outputs inside one stage of the speaker network, for the checks. */
struct SpeakerStageParts {
    /** The two-dimensional part's output flattened to one dimension, [C F, frames / the stage's time stride]. */
    ggml_tensor * conv = nullptr;
    /** The time block's output, [C F, frames / the stage's time stride]. */
    ggml_tensor * tcm = nullptr;
};

/**
 * The speaker network of a model that follows a speaker (fastconformer.speaker.network "redimnet2"): Haas-ASR's
 * SpeakerEmbedder (haas_asr/speaker.py), ReDimNet2Wrap of haas_asr/_redimnet2/redimnet2.py in evaluation, which turns
 * an enrollment, the 16 kHz mono audio of one speaker alone, into a unit-length voiceprint.
 *
 * The front end runs on the host in double precision, as NemoFrontend does and for the same reason. A feature map in
 * one dimension is [C F, frames] (ne0 = C F), the channels of each frequency together, as to1d() flattens [C, F, T];
 * in two dimensions [C, F, frames], channels fastest, so that to1d() and to2d() are reshapes. A stage's grouped
 * convolution strides both axes with a kernel as large as its stride, and is a sum over its taps of products of
 * strided views; the depthwise convolutions run on ggml_conv_2d_dw_direct()'s channel-fastest layout.
 */
class Speaker {
public:
    Speaker(const ModelFile & m, ggml_backend_t backend);

    /**
     * The voiceprint of `samples`, mono at the model's sample rate, [dim()]. Audio of a length check_length() refuses
     * is refused naming "audio".
     */
    std::vector<float> embed(const std::vector<float> & samples) const;

    /**
     * Refuses an enrollment of `samples` samples shorter than min_samples() or longer than max_samples(), as
     * embed_speaker() refuses it, with an Error of Fault::OutOfRange naming `input`.
     */
    void check_length(size_t samples, const std::string & input) const;

    /** The front end's features of `samples`, [frames(samples.size()), mels] row-major (ggml [mels, frames]). */
    std::vector<float> features(const std::vector<float> & samples) const;
    /** The frames of the features of `samples` samples. */
    int64_t frames(size_t samples) const;
    /** The frames the network keeps of `frames`, the first whole multiple of its time stride. */
    int64_t kept(int64_t frames) const { return frames / time_stride_ * time_stride_; }

    /** The voiceprint of `features` ([frames, mels] row-major) as a node of `g`, [dim()]. */
    ggml_tensor * build(Graph & g, const std::vector<float> & features, int64_t frames) const;

    /** The stem's output, after its group norm, of features [mels, frames], [C F, frames]. */
    ggml_tensor * stem(ggml_context * ctx, ggml_tensor * features) const;
    /** Stage `index`'s output of the stem's and the earlier stages' outputs `maps`, [C F, frames] each. */
    ggml_tensor * stage(ggml_context * ctx, int index, const std::vector<ggml_tensor *> & maps, SpeakerStageParts * parts = nullptr) const;
    /** The weighted sum of the stem's and every stage's output, [C F, frames]. */
    ggml_tensor * aggregate(ggml_context * ctx, const std::vector<ggml_tensor *> & maps) const;
    /** The head's output of the weighted sum, flattened output channel by output channel, [outputs F', frames]. */
    ggml_tensor * head(ggml_context * ctx, ggml_tensor * aggregated) const;
    /** The attentive statistics pooling of the head's output: the means, then the standard deviations, [2 outputs F']. */
    ggml_tensor * pool(ggml_context * ctx, ggml_tensor * head) const;
    /** The embedding of the pooled statistics, before its normalization, [dim()]. */
    ggml_tensor * embedding(ggml_context * ctx, ggml_tensor * pooled) const;
    /** The embedding normalized to unit length. */
    ggml_tensor * voiceprint(ggml_context * ctx, ggml_tensor * embedding) const;

    int stages() const { return (int) stages_.size(); }
    int dim() const { return dim_; }
    int mels() const { return mels_; }
    size_t min_samples() const { return min_samples_; }
    size_t max_samples() const { return max_samples_; }

private:
    /** A stage's shape: its input and output channels and frequencies, strides and widths. */
    struct Stage {
        int64_t channels_in, freqs_in, channels, freqs, expanded, groups, freq_stride, time_stride, hidden;
        int blocks;
    };

    /** The weighted sum of `maps` by the softmax weights `weights` [C F, maps]. */
    ggml_tensor * mix(ggml_context * ctx, const std::vector<ggml_tensor *> & maps, ggml_tensor * weights) const;
    /** The group norm of a feature map [C F, frames] with the weight and bias named `name`. */
    ggml_tensor * group_norm(ggml_context * ctx, ggml_tensor * x, const std::string & name) const;
    /** A stage's grouped convolution of its input [C, F, frames]. */
    ggml_tensor * stride_conv(ggml_context * ctx, const Stage & s, const std::string & name, ggml_tensor * x, int64_t frames) const;
    /** A stage's time block, TimeContextBlock1d with conv+att, on [C F, frames]. */
    ggml_tensor * time_block(ggml_context * ctx, const Stage & s, const std::string & name, ggml_tensor * x) const;

    const ModelFile & m_;
    ggml_backend_t backend_;
    size_t min_samples_, max_samples_;
    int n_fft_, hop_, window_, bins_, mels_, channels_, heads_, groups_, dim_;
    int64_t width_, time_stride_;
    float preemphasis_, eps_, norm_guard_, layer_norm_eps_, group_norm_eps_, pool_std_guard_;
    std::vector<int32_t> kernels_;
    std::vector<Stage> stages_;
    /** The window and the filterbank [mels, bins] row-major, in double precision. */
    std::vector<double> window_values_, filterbank_;
    RealFft fft_;
};

}  // namespace fastconformer
