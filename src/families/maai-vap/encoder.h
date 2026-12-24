#pragma once

#include <memory>
#include <vector>

#include "model-file.h"

namespace maai_vap {

/** A pair of synchronized streams with state kept for one conversation. */
class Encoder {
public:
    virtual ~Encoder() = default;
    /** Takes 1,280 samples from each speaker and gives the two projected vectors in channel order. */
    virtual std::vector<float> step(const float * a, const float * b) = 0;
};

/** Starts the cpc encoder with empty history. */
std::unique_ptr<Encoder> make_cpc(const ModelFile & m, ggml_backend_t backend);
/** Checks the cpc configuration and appends its weights and projection. */
void cpc_tensors(const ModelFile & m, std::vector<TensorSpec> & t);

/** Starts the mimi encoder with empty history. */
std::unique_ptr<Encoder> make_mimi(const ModelFile & m, ggml_backend_t backend);
/** Checks the mimi configuration and appends its weights and projection. */
void mimi_tensors(const ModelFile & m, std::vector<TensorSpec> & t);

/** Starts the nemotron encoder with empty history. */
std::unique_ptr<Encoder> make_nemotron(const ModelFile & m, ggml_backend_t backend);
/** Checks the nemotron configuration and appends its weights and projection. */
void nemotron_tensors(const ModelFile & m, std::vector<TensorSpec> & t);

/** Starts the voxtral encoder with empty history. */
std::unique_ptr<Encoder> make_voxtral(const ModelFile & m, ggml_backend_t backend);
/** Checks the voxtral configuration and appends its weights and projection. */
void voxtral_tensors(const ModelFile & m, std::vector<TensorSpec> & t);

}  // namespace maai_vap
