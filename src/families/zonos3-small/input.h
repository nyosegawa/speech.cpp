#pragma once

#include "model-file.h"

namespace zonos3 {

enum class Use { Voice, Transcription };

/** Adds the weights shared by the wave encoder and the two uses of the reference compressor. */
std::vector<TensorSpec> input_tensors(const ModelFile & model);

/** One clip at a time. The wave encoder yields 1024 floats per frame and the compressor 2560 per prompt row. */
class Input {
public:
    Input(const ModelFile & model, ggml_backend_t backend);
    /** Converts 44.1 kHz mono samples to 92-sample patches, completing the final frame with zeros. */
    std::vector<float> patches(const std::vector<float> & audio) const;
    /** Runs one of the six transformer stages and its temporal merge. */
    std::vector<float> stage(int index, const std::vector<float> & tokens) const;
    /** Encodes one clip before any grouping or rounding of its latents. */
    std::vector<float> encode(const std::vector<float> & audio) const;
    /** Projects a single clip without letting an attention window or group cross a clip boundary. */
    std::vector<float> compress(Use use, const std::vector<float> & latents) const;

private:
    const ModelFile & m_;
    ggml_backend_t backend_;
};

}  // namespace zonos3
