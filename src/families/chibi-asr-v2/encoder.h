#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "graph.h"
#include "model-file.h"

namespace chibi_asr_v2 {

/** Intermediate results of the encoder, for the checks; each [width, frames]. */
struct EncoderStages {
    /** The output of the convolutions before the stacks, at 50 frames a second. */
    ggml_tensor * embed = nullptr;
    /** The stream after each stack, at 50 frames a second. */
    std::vector<ggml_tensor *> stacks;
    /** The encoder's output, at 25 frames a second, before its projection. */
    ggml_tensor * out = nullptr;
};

class Encoder;

/**
 * What a stream's encoder keeps from one chunk to the next, on the backend that computes it: the last frames of the
 * input of each module that looks back. Attention sees streaming.left_frames of the past, at each stack's rate, and masks
 * those from before the audio's start; a convolution hears zeros there.
 */
class EncoderCache {
public:
    EncoderCache(const Encoder & encoder, ggml_backend_t backend);

    /** Forgets the audio heard. */
    void clear();

    /** The modules of a layer that look back, in the order they compute. */
    enum Module { Key, Nonlin, Value1, Conv1, Value2, Conv2, kModules };
    using Layer = std::array<ggml_tensor *, kModules>;

    /** The ConvNeXt block's input, [channels, bins, frames]. */
    ggml_tensor * convnext = nullptr;
    /** Of each layer of each stack, each module's input, [width, frames]. */
    std::vector<std::vector<Layer>> stacks;

private:
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx_;
    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer_;
};

/**
 * chibi-asr-v2's encoder, the package's model.py and zipformer.py: icefall's Zipformer2. Three convolutions, a ConvNeXt
 * block and a linear layer give 50 frames a second from the log-mel's 100; six stacks follow, each at 50 frames a second
 * over its factor, whose layers share the weights of one attention between a nonlinear attention and two self-attentions,
 * with two convolution modules, three feed-forward layers and two bypasses; and the last stack's output, downsampled by
 * 2, is projected to the joiner's width.
 *
 * The attention's scores are the products of queries and keys, unscaled, plus those of a position query with an encoding
 * of the distance from target to source. A convolution module adds a causal depthwise convolution to one that sees the
 * frames of its chunk alone, whose output is scaled near the chunk's edges. A whole utterance is one chunk with nothing
 * before it.
 */
class Encoder {
public:
    explicit Encoder(const ModelFile & m);

    /**
     * The encoder's output for `features` ([frames, mels] row-major), a whole utterance and `padding` frames after it, with
     * zeros in place of those after these, [joint width, output_frames(frames - padding)]. The encoder computes the frames of
     * the padding as in the batches it was trained on, where shorter utterances ended in padding: they are the source of no
     * attention and zeros to the convolution modules, but a downsampled frame at the utterance's end holds some of them. The
     * stages leave them out too.
     */
    ggml_tensor * whole(Graph & g, const std::vector<float> & features, int64_t frames, int64_t padding, EncoderStages * stages = nullptr) const;

    /** The encoder's output `out`, at 25 frames a second, projected to the joiner's width: the end of either graph. */
    ggml_tensor * project(ggml_context * ctx, ggml_tensor * out) const { return linear(ctx, out, "enc.proj"); }

    /** The graph of a stream's chunk, whose inputs each chunk sets (set()) before it is computed. */
    struct Chunk {
        /** The features, [mels, chunk_features()]. */
        ggml_tensor * features = nullptr;
        /** For each stack, the mask of the frames its attention sees, [past and chunk, chunk]; stacks of a rate share one. */
        std::vector<ggml_tensor *> masks;
        /** The encoder's output, [joint width, chunk_frames() / 2]. */
        ggml_tensor * out = nullptr;
    };

    /** Puts into `g` the graph of a chunk that hears what `cache` keeps and leaves there what the next one hears. */
    Chunk chunk(Graph & g, const EncoderCache & cache, EncoderStages * stages = nullptr) const;

    /** Gives `chunk` in `g` the features of the chunk at `index`, counted from 0 since `cache` was cleared. */
    void set(Graph & g, const Chunk & chunk, const std::vector<float> & features, int64_t index) const;

    /** The features a chunk advances by, and those it reads: these, and the ones after them that its convolutions see. */
    int64_t chunk_step() const { return 2 * chunk_; }
    int64_t chunk_features() const;

    /** The output's frames for `frames` frames of a whole utterance's features. */
    int64_t output_frames(int64_t frames) const;

    int joint_width() const { return joint_; }

private:
    friend class EncoderCache;

    struct Stack {
        int64_t width;
        int factor, layers, heads, kernel;
        /** The weights of its downsampling, none for a stack at the full rate. */
        std::vector<float> downsample;
        /** The exponential of each layer's log_scale of its norm. */
        std::vector<float> scales;
    };

    /** A swoosh of `x`, log(1 + exp(x - shift)) - slope x - offset, `constants` holding the three. */
    static ggml_tensor * swoosh(ggml_context * ctx, ggml_tensor * x, const std::vector<float> & constants);
    /** A BiasNorm: `x` over the root mean square of x less the bias `name`, times `scale`. */
    ggml_tensor * bias_norm(ggml_context * ctx, ggml_tensor * x, const std::string & name, float scale) const;
    /** A Bypass: `before` + (`after` - `before`) times the tensor `name`. */
    ggml_tensor * bypass(ggml_context * ctx, ggml_tensor * before, ggml_tensor * after, const std::string & name) const;
    ggml_tensor * linear(ggml_context * ctx, ggml_tensor * x, const std::string & name) const;
    ggml_tensor * feed_forward(ggml_context * ctx, ggml_tensor * x, const std::string & name) const;
    /**
     * The convolutions before the stacks, on `features` [mels, frames]: with `left`, the chunk's frames less the ConvNeXt
     * block's frames ahead; without, every frame, zeros on either side.
     */
    ggml_tensor * embed(Graph & g, ggml_tensor * features, ggml_tensor * left) const;
    /**
     * A convolution module on `x` after the frames `left`, or after zeros where it is null. The frames of `x` from `heard` on
     * are padding, zeros to its convolutions, which still take the last of them for the chunk's end.
     */
    ggml_tensor * convolution(Graph & g, ggml_tensor * x, int64_t heard, ggml_tensor * left, int kernel, const std::string & name) const;
    /**
     * One layer of `stack`, its norm scaled by `scale`, on `x` [width, t], whose frames from `heard` on are padding. Its
     * attention sees the frames of the past and the first `heard` of `x`; `offsets` encodes the distances to them, from that
     * of the first of them to the last frame of `x` to that of the last of them to the first; `mask` hides those from before
     * the audio's start, and `left` holds the modules' past, the last two null for a whole utterance.
     */
    ggml_tensor * layer(Graph & g, ggml_tensor * x, int64_t heard, ggml_tensor * offsets, ggml_tensor * mask, const EncoderCache::Layer * left,
                        const Stack & stack, float scale, const std::string & name) const;
    /**
     * The stacks and the projection, on the convolutions' output `x`, whose frames from `heard` on are padding, which the
     * result leaves out; `masks` and `cache` are null for a whole utterance, and a stream has no padding.
     */
    ggml_tensor * stacks(Graph & g, ggml_tensor * x, int64_t heard, const std::vector<ggml_tensor *> * masks, const EncoderCache * cache,
                         EncoderStages * stages) const;
    /** The encoding of the distances from `first` to `last`, [position width, last - first + 1] (positions()). */
    ggml_tensor * positions(Graph & g, int64_t first, int64_t last) const;

    const ModelFile & m_;
    std::vector<Stack> stacks_;
    std::vector<float> swoosh_l_, swoosh_r_, output_downsample_;
    float embed_scale_;
    int query_, value_, pos_, encoding_, joint_, mels_;
    int64_t chunk_, left_;
};

}  // namespace chibi_asr_v2
