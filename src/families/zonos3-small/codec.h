#pragma once

#include "model-file.h"
#include "stream.h"

namespace zonos3 {

/** Describes the whole-clip decoder of the ten ZAC codebooks. */
std::vector<TensorSpec> codec_tensors(const ModelFile & m);

class Codec {
public:
    Codec(const ModelFile & m, ggml_backend_t backend) : m_(m), backend_(backend) {}
    /** Sums the semantic prediction and the nine residual codebooks. */
    std::vector<float> latents(const std::vector<int32_t> & codes) const;
    /** Doubles the frame rate before every stage after the first. */
    std::vector<float> stage(int index, const std::vector<float> & input) const;
    /** Applies the eight causal convolution blocks at 240 frames per second. */
    std::vector<float> head(const std::vector<float> & input) const;
    /** Mixes both inverse STFTs and resamples the waveform to 44.1 kHz. */
    std::vector<float> synthesize(const std::vector<float> & frames) const;
    /** Decodes an entire clip of frame-major codes. */
    std::vector<float> decode(const std::vector<int32_t> & codes) const;

private:
    const ModelFile & m_;
    ggml_backend_t backend_;
};

/** Decodes growing prefixes and passes only the samples that no later frame changes. */
class AudioStream {
public:
    using Sink = std::function<bool(const float *, size_t)>;
    AudioStream(const ModelFile & m, ggml_backend_t backend, Sink sink) : codec_(m, backend), sink_(std::move(sink)) {}
    /** Appends a completed codec frame. A false return asks the sampler to stop. */
    bool push(const Codes & frame);
    /** Flushes the withheld samples at the end of the utterance. */
    bool end();

private:
    Codec codec_;
    Sink sink_;
    Ids codes_;
    size_t sent_ = 0, next_ = 4;
    bool emit(bool final);
};

}  // namespace zonos3
