#pragma once

#include <memory>

#include "delta-net.h"
#include "keys-values.h"
#include "text.h"

namespace zonos3 {

/** Describes the language model shared by speech recognition and synthesis. */
std::vector<TensorSpec> backbone_tensors(const ModelFile & model);

enum class Head { Audio, Text };

/** Only the first two audio codebooks enter the model. A context row uses its projected vector instead. */
struct Row {
    int text;
    int first = 4097;
    int second = 4097;
};

/** One sequence owns the attention cache and the recurrent states. */
class Backbone {
public:
    Backbone(const ModelFile & model, ggml_backend_t backend, int capacity);
    /** Prefills the text and reference rows, in blocks bounded by the graph's capacity. */
    std::vector<float> prompt(const Ids & ids, const std::vector<float> & features, Head head);
    /** Appends rows, replacing text padding with the supplied context in order, and returns the last row's logits. */
    std::vector<float> run(const std::vector<Row> & rows, const std::vector<float> & context, Head head);
    int position() const { return position_; }

private:
    const ModelFile & m_;
    ggml_backend_t backend_;
    int position_ = 0;
    KeysValues cache_;
    DeltaNet recurrent_;
    std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)> alloc_;
};

}  // namespace zonos3
