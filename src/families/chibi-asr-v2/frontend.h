#pragma once

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "fft.h"
#include "model-file.h"

namespace chibi_asr_v2 {

/**
 * chibi-asr-v2's log-mel, Frontend of the package's audio.py: a frame of the window's length every hop_samples from the
 * first sample on, none past the last, windowed by fe.window and padded to n_fft, its power spectrum through
 * fe.filterbank, the log of each filter's energy with log_floor added, less fe.mean, over fe.std. torch computes it in
 * float32; this computes the transform in double precision and the rest in float32.
 */
class Frontend {
public:
    explicit Frontend(const ModelFile & m);

    /** The frames of `samples` samples: none for fewer than the window. */
    int64_t frames(size_t samples) const;

    /** The features of `samples`, mono at sample_rate(), [frames(samples.size()), mels] row-major. */
    std::vector<float> features(const std::vector<float> & samples) const;

    /** Puts `count` frames of digital silence after the frames of `features`. */
    void append_silence(std::vector<float> & features, int64_t count) const;

    int sample_rate() const { return sample_rate_; }
    int mels() const { return mels_; }
    int hop() const { return hop_; }

private:
    int sample_rate_, hop_, n_fft_;
    float log_floor_;
    std::vector<float> window_, filterbank_, mean_, std_;
    int mels_;
    /** The first and past the last bin of each filter's nonzero weights. */
    std::vector<std::pair<int64_t, int64_t>> spans_;
    RealFft fft_;
    /** The frame of digital silence, [mels]. */
    std::vector<float> silence_;
};

}  // namespace chibi_asr_v2
