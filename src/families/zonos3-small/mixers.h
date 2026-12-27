#pragma once

#include "keys-values.h"
#include "model-file.h"

namespace zonos3 {

/** Returns one residual mixture per row. The running partial block participates alongside the completed blocks. */
ggml_tensor * residual(Graph & graph, const std::vector<ggml_tensor *> & bank, ggml_tensor * partial,
                       ggml_tensor * queries, int index, float eps);

/** Applies the global attention layer and appends the new keys and values to the sequence. */
ggml_tensor * attention(Graph & graph, const ModelFile & model, int layer, ggml_tensor * input,
                        KeysValues & cache, int64_t first, ggml_tensor * pos, ggml_tensor * mask);

/** Runs the dense SwiGLU in the first block. */
ggml_tensor * dense(Graph & graph, const ModelFile & model, ggml_tensor * input);

struct Selection {
    ggml_tensor * ids;
    ggml_tensor * scores;
};

/** Chooses eight experts by bias-corrected logits and weights them by their original logits. */
Selection route(Graph & graph, const ModelFile & model, int layer, ggml_tensor * input);

/** Runs the routed SwiGLU experts in the compressed space and projects their weighted sum back. */
ggml_tensor * experts(Graph & graph, const ModelFile & model, int layer, ggml_tensor * input);

}  // namespace zonos3
