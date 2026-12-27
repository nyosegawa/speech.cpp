#pragma once

#include <random>

#include "backbone.h"
#include "codec.h"
#include "stream.h"

namespace zonos3 {

struct Sampling {
    float temperature = 0.75f;
    int top_k = 80;
    float top_p = 0.69f;
    float penalty = 2.4f;
};

/** The audio and text heads draw eleven uniforms together, even on steps that produce no text. */
class Sampler {
public:
    Sampler(Sampling settings, uint64_t seed);
    /** Samples ten codes, tracking repeated codes in the first six columns for the next 96 rows. */
    Codes sample(const std::vector<float> & logits, const Controls & ctl);

private:
    Sampling settings_;
    std::mt19937 rng_;
    std::array<Codes, 96> recent_{};
    int seen_ = 0;
};

struct Voice {
    std::vector<float> latents;
    std::string transcript;
};

struct Speech {
    bool cancelled;
    bool limited;
};

/** Generates speech for all turns, passing completed audio to the sink. */
Speech speak(const ModelFile & m, ggml_backend_t backend, const std::string & words, const std::string & instructions,
             const std::vector<Voice> & voices, bool pauses, int limit, Sampling settings, uint64_t seed, AudioStream::Sink sink,
             const std::function<bool()> & stopped);

}  // namespace zonos3
