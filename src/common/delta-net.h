#pragma once

#include "graph.h"
#include "model-file.h"

/**
 * The recurrent state of each Gated DeltaNet layer of the run, [key dim, value dim, value heads] with the key channel
 * fastest as ggml_gated_delta_net() keeps it, and the inputs of its convolution's last rows, [width - 1, channels].
 */
struct DeltaNet {
    ggml_context * ctx = nullptr;
    ggml_backend_buffer_t buffer = nullptr;
    std::vector<ggml_tensor *> delta, conv;

    DeltaNet(ggml_backend_t backend, int layers, int key_dim, int value_dim, int value_heads, int width, int64_t channels);
    ~DeltaNet();
    DeltaNet(const DeltaNet &) = delete;
    DeltaNet & operator=(const DeltaNet &) = delete;

    /** Applies a layer's causal convolution, recurrent update, output gate and projection. */
    ggml_tensor * mix(Graph & graph, const ModelFile & model, const std::string & prefix, int layer, ggml_tensor * x, float eps);
};
