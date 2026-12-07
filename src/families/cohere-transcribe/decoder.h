#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "graph.h"
#include "model-file.h"

namespace cohere_transcribe {

/** What the decoding of one chunk wrote: the ids after the prompt, the end token included where it came. */
struct Generation {
    std::vector<int32_t> ids;
    /** Whether the prompt and the ids reached generate()'s max_length before the end token. */
    bool limited = false;
};

/**
 * CohereAsrV2Decoder with its tied output matrix, decoding greedily as generate() does with the checkpoint's
 * generation config: pre-RMSNorm layers of causal grouped-query self-attention with per-head RMSNorm of the queries and
 * keys before RoPE, cross-attention over the bridged encoder output with per-head RMSNorm of its queries and keys and no
 * RoPE, and a SwiGLU feed-forward; a final RMSNorm, and the logits through the token embeddings.
 *
 * A chunk's decoding builds one graph of a step, which every step of the chunk computes again with its token, its
 * position and the mask of the positions so far: the self-attention's keys and values go into a cache of max_length
 * positions, written at the step's row, and the cross-attention's keys and values of the chunk are computed once.
 */
class Decoder {
public:
    Decoder(const ModelFile & m, ggml_backend_t backend);
    ~Decoder();

    /**
     * Decodes after `prompt` over `bridged`, [hidden, frames] in ggml order as the encoder's graph reads it back: greedily,
     * or, with `forced`, feeding those ids in turn whatever the logits say. `logits`, when given, gets the logits of each
     * id written, [steps, vocab] row-major. `progress` hears the ids written so far; false stops the decoding, and what
     * it returns is then incomplete.
     */
    Generation generate(const std::vector<float> & bridged, int64_t frames, const std::vector<int32_t> & prompt,
                        const std::function<bool(size_t)> & progress, const std::vector<int32_t> * forced = nullptr,
                        std::vector<float> * logits = nullptr);

    /** The most ids a chunk's decoding writes after a prompt of `prompt` ids. */
    int64_t max_new_tokens(size_t prompt) const { return max_length_ - (int64_t) prompt; }
    int vocab() const { return vocab_; }
    int hidden() const { return hidden_; }

private:
    struct Session;

    ggml_tensor * rms_norm(ggml_context * ctx, ggml_tensor * x, const std::string & name) const;

    const ModelFile & m_;
    ggml_backend_t backend_;
    int hidden_, layers_, heads_, kv_heads_, head_dim_, vocab_;
    int64_t max_length_;
    int32_t eos_;
    float eps_, rope_theta_;
};

}  // namespace cohere_transcribe
