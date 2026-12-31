#include "frontend.h"

#include <cmath>
#include <complex>

#include "graph.h"

namespace chibi_asr_v2 {

Frontend::Frontend(const ModelFile & m)
    : sample_rate_((int) m.u32("speech.sample_rate")),
      hop_((int) m.u32("chibi-asr-v2.frontend.hop_samples")),
      n_fft_((int) m.u32("chibi-asr-v2.frontend.n_fft")),
      log_floor_(m.f32("chibi-asr-v2.frontend.log_floor")),
      window_(Graph::read(m.tensor("fe.window"))),
      filterbank_(Graph::read(m.tensor("fe.filterbank"))),
      mean_(Graph::read(m.tensor("fe.mean"))),
      std_(Graph::read(m.tensor("fe.std"))),
      mels_((int) mean_.size()),
      fft_(n_fft_) {
    const int64_t bins = n_fft_ / 2 + 1;
    for (int b = 0; b < mels_; b++) {
        const float * w = &filterbank_[(size_t) b * (size_t) bins];
        int64_t first = 0, last = bins;
        while (first < bins && w[first] == 0) first++;
        while (last > first && w[last - 1] == 0) last--;
        spans_.push_back({first, last});
    }
    silence_ = features(std::vector<float>(window_.size(), 0.0f));
}

int64_t Frontend::frames(size_t samples) const {
    return samples < window_.size() ? 0 : (int64_t) (samples - window_.size()) / hop_ + 1;
}

void Frontend::append_silence(std::vector<float> & features, int64_t count) const {
    for (int64_t f = 0; f < count; f++) features.insert(features.end(), silence_.begin(), silence_.end());
}

std::vector<float> Frontend::features(const std::vector<float> & samples) const {
    const int64_t count = frames(samples.size()), bins = n_fft_ / 2 + 1;
    std::vector<float> out((size_t) (count * mels_)), power((size_t) bins);
    std::vector<double> padded((size_t) n_fft_, 0.0);
    std::vector<std::complex<double>> spectrum((size_t) bins);
    for (int64_t f = 0; f < count; f++) {
        const float * frame = &samples[(size_t) (f * hop_)];
        for (size_t s = 0; s < window_.size(); s++) padded[s] = (double) (frame[s] * window_[s]);
        fft_.transform(padded.data(), spectrum.data());
        for (int64_t k = 0; k < bins; k++) power[(size_t) k] = (float) std::norm(spectrum[(size_t) k]);
        for (int b = 0; b < mels_; b++) {
            const float * weights = &filterbank_[(size_t) b * (size_t) bins];
            float energy = 0;
            for (int64_t k = spans_[(size_t) b].first; k < spans_[(size_t) b].second; k++) energy += weights[k] * power[(size_t) k];
            out[(size_t) (f * mels_ + b)] = (std::log(energy + log_floor_) - mean_[(size_t) b]) / std_[(size_t) b];
        }
    }
    return out;
}

}  // namespace chibi_asr_v2
