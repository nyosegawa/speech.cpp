#pragma once

#include <memory>

#include "delta-net.h"
#include "keys-values.h"
#include "text.h"

namespace zonos3 {

constexpr int layers = 48;
constexpr size_t prompt_block = 256;
// A full cache takes 768 MiB. Two 32-head F32 score tensors span a block and the whole context.
// The remaining 256 MiB covers the recurrent states, activations and graph inputs.
constexpr uint64_t working_bytes = (1ull << 30) + 2ull * 32 * sizeof(float) * prompt_block * 16384;

/** Describes the language model shared by speech recognition and synthesis. */
std::vector<TensorSpec> backbone_tensors(const ModelFile & model);

enum class Head { Audio, Text };

/** Only the first two audio codebooks enter the model. A context row uses its projected vector instead. */
struct Row {
    int text;
    int first = 4097;
    int second = 4097;
};

/** A loaded model reuses its attention cache and recurrent states across requests. */
class Backbone {
public:
    Backbone(const ModelFile & model, ggml_backend_t backend, ggml_backend_t cpu, Head head);
    /** Starts an independent sequence, retaining the graph buffers and the cache storage. */
    void start(int capacity);
    ggml_backend_t backend() const { return backend_; }
    /** Prefills the text and reference rows, in blocks bounded by the graph's capacity. */
    std::vector<float> prompt(const Ids & ids, const std::vector<float> & features, Head head);
    /** Appends rows, replacing text padding with the supplied context in order, and returns the last row's logits. */
    std::vector<float> run(const std::vector<Row> & rows, const std::vector<float> & context, Head head);
    int position() const { return position_; }

private:
    ggml_tensor * build(Graph & g, const std::vector<Row> & rows, const std::vector<float> & context, Head head);
    const ModelFile & m_;
    ggml_backend_t backend_;
    std::unique_ptr<ggml_backend_sched, decltype(&ggml_backend_sched_free)> sched_{nullptr, ggml_backend_sched_free};
    int position_ = 0;
    std::unique_ptr<KeysValues> cache_;
    DeltaNet recurrent_;
    std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)> alloc_;
};

}  // namespace zonos3
