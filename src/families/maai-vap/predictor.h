#pragma once

#include <array>
#include <memory>
#include <vector>

#include "encoder.h"

namespace maai_vap {

struct Prediction {
    float vad[2], bins[2][4], now[2], future[2];
};

/** One pair of speakers, including a rolling window of channel and cross-channel attention. */
class Predictor {
public:
    Predictor(const ModelFile & model, ggml_backend_t backend);
    /** Builds only the prediction network for checks from the reference encoder's features. */
    Predictor(const ModelFile & model, ggml_backend_t backend, const std::vector<float> & prefix);
    ~Predictor();
    /** Gives the next frame's inputs to the channel transformer, in speaker order. */
    std::vector<float> encode(const float * a, const float * b);
    /** Projects one pair of encoded vectors into future speech activity and advances the attention window. */
    Prediction predict(const std::vector<float> & encoded, std::vector<float> * logits = nullptr);

private:
    struct Trunk;
    std::unique_ptr<Trunk> trunk_;
    std::vector<std::unique_ptr<Encoder>> encoders_;
    bool teacher_;
};

}  // namespace maai_vap
