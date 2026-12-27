#pragma once

#include "graph.h"
#include "model-file.h"

namespace zonos3 {

/** Runs a single acoustic stage and reads its float32 output. */
std::vector<float> evaluate(Graph & graph, ggml_backend_t backend, ggml_tensor * result);

/** Builds banded attention or the reference compressor's full bidirectional attention with query temperature. */
ggml_tensor * attention(Graph & graph, ggml_tensor * qkv, int hd, float period, int history, int ahead, ggml_tensor * temperature);

/** Applies the transformer layers shared by the wave encoder and the codec decoder. */
ggml_tensor * acoustic_layers(Graph & graph, const ModelFile & model, const std::string & prefix, ggml_tensor * input, int layers,
                              float eps, float period, int history, int ahead);

}  // namespace zonos3
