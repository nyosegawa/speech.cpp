#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

#include "encoder.h"
#include "frontend.h"
#include "graph.h"

namespace chibi_asr_v2 {

/**
 * The encoder of a stream, the package's Chunks: the encoder's rows of each chunk of 320 ms, computed once the features
 * it reads have come, 465 ms of audio for the first chunk and 320 ms more for each later one. The end of the audio is
 * followed by the features of digital silence: decoder.tail_frames of them, and what fills the last chunk. The chunks
 * depend on the audio alone, however it is cut.
 *
 * Every chunk is one graph of the same shape, built once and computed again, with what it hears of the past in an
 * EncoderCache of the stream's own.
 */
class StreamEncoder {
public:
    /** What takes each chunk's rows, [frames, joint width] row-major; false stops the stream for good. */
    using Sink = std::function<bool(const std::vector<float> & rows)>;

    /** A stream on `frontend` and `encoder`, which outlive it, computed on `backend`; `stages`, for a check, is given each stage. */
    StreamEncoder(const Frontend & frontend, const Encoder & encoder, int tail_frames, ggml_backend_t backend, EncoderStages * stages = nullptr);
    ~StreamEncoder();
    StreamEncoder(const StreamEncoder &) = delete;
    StreamEncoder & operator=(const StreamEncoder &) = delete;

    /** Takes the next `n` samples and gives `sink` the chunks they complete. */
    void push(const float * samples, size_t n, const Sink & sink);

    /** Ends the audio and gives `sink` the chunks left. */
    void end(const Sink & sink);

private:
    /** Computes the chunks whose features have come. */
    void compute(const Sink & sink);

    const Frontend & frontend_;
    const Encoder & encoder_;
    int64_t tail_;
    ggml_backend_t backend_;
    ggml_gallocr_t allocr_;
    EncoderCache cache_;
    Graph graph_;
    Encoder::Chunk chunk_;
    /** The samples no frame of features has passed, and the features no chunk has. */
    std::vector<float> samples_, features_;
    /** The chunks computed. */
    int64_t chunks_ = 0;
    bool stopped_ = false;
};

}  // namespace chibi_asr_v2
