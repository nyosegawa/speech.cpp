#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "decoder.h"
#include "encoder.h"
#include "frontend.h"
#include "model-file.h"
#include "split.h"
#include "text.h"

namespace cohere_transcribe {

/** What a recognition asks of the model besides its audio: the language it forces, or none, and the transcript mode. */
struct RecognitionRequest {
    /** An index of general.languages, or none to let the model detect the language. */
    std::optional<size_t> language;
    /** An index of prompt.mode_names: verbatim keeps fillers and repetitions, clean leaves them out. */
    size_t mode = 0;
};

/** What a recognition found: its text, and whether the decoding of a chunk reached the most ids the model writes. */
struct Recognition {
    std::string text;
    bool limited = false;
};

/** What the recognition of one chunk did, for the checks: its bounds in samples, its prompt, ids and text. */
struct ChunkReport {
    int64_t begin = 0, end = 0;
    std::vector<int32_t> prompt, ids;
    std::string text;
    bool limited = false;
};

/**
 * Cohere Transcribe 2.0 as transformers' processor.apply_transcription_request(), model.generate() and
 * processor.decode() run it: the audio cut into chunks of up to 35 s at quiet points; for each chunk its features,
 * the encoder and the bridge, and greedy decoding after the prompt of the request's mode and language; each chunk's
 * text decoded and the texts joined. It reads one GGUF file and computes on one backend, a chunk at a time.
 */
class Recognizer {
public:
    Recognizer(const std::string & path, ggml_backend_t backend);

    /**
     * Recognizes mono samples at sample_rate(). `progress` hears how far the work has come, from 0 to 1, of each chunk an
     * equal share, of which the encoder takes a third and the ids written the rest; false stops the work, and what it
     * returns is then not a recognition. `chunks`, when given, gets the report of each chunk.
     */
    Recognition recognize(const std::vector<float> & samples, const RecognitionRequest & request, const std::function<bool(double)> & progress,
                          std::vector<ChunkReport> * chunks = nullptr);

    /** The decoder's prompt of a request. */
    std::vector<int32_t> prompt(const RecognitionRequest & request) const;

    /** The bridged encoder output of a chunk of samples, [hidden, frames] in ggml order, and its frames. */
    std::vector<float> encode(const std::vector<float> & chunk, int64_t & frames);

    int sample_rate() const { return frontend_.sample_rate(); }
    const std::vector<std::string> & languages() const { return languages_; }
    const std::vector<std::string> & modes() const { return modes_; }

    const ModelFile & model() const { return model_; }
    const Frontend & frontend() const { return frontend_; }
    const Encoder & encoder() const { return encoder_; }
    Decoder & decoder() { return decoder_; }
    const Text & text() const { return text_; }
    const Splitter & splitter() const { return splitter_; }
    ggml_backend_t backend() const { return backend_; }

private:
    ModelFile model_;
    ggml_backend_t backend_;
    Frontend frontend_;
    Encoder encoder_;
    Decoder decoder_;
    Text text_;
    Splitter splitter_;
    std::vector<std::string> languages_, modes_;
    std::vector<int32_t> prefix_, mode_ids_, language_ids_;
    int32_t auto_language_;
};

}  // namespace cohere_transcribe
