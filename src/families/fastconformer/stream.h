#pragma once

#include <cstddef>
#include <functional>
#include <memory>
#include <string>
#include <variant>
#include <vector>

#include "buffered.h"
#include "decoder.h"
#include "recognizer.h"

namespace fastconformer {

/**
 * How a stream encodes: under a window by Haas-ASR's buffered steps, for a model trained to stream as well
 * (Recognizer::buffered()), or chunk by chunk with the encoder's caches and a language prompt, for a cache-aware
 * streaming model (Recognizer::streaming()).
 */
using StreamEncoding = std::variant<Window, Streaming>;

/**
 * Told, before each step or chunk, the sample of the audio its buffer or its features reach; answering false stops the
 * stream for good.
 */
using StreamProgress = std::function<bool(size_t through)>;

/**
 * A recognition of mono audio at the model's rate that arrives a piece at a time. Each buffered step or chunk is
 * computed once the audio it depends on has arrived and the audio after it says it is not the last, and its frames go to
 * a greedy decoding that continues its state from one to the next. The steps and chunks, their computation and the
 * frames each passes to the decoding depend on the audio alone, so that the tokens are the same however the audio is
 * cut, and a recognition of the whole audio is this stream given all of it at once.
 *
 * A buffered step's buffer is heard as a recording of its own, its features normalized over it, the encoder restricted
 * by the window placed on it, following the speaker of a voiceprint in focus mode where one is given. A cache-aware
 * stream computes each frame of features once the samples of its window have arrived (NemoFrontend), and at the end the
 * frames Recognizer::features() adds: those of the zeros up to a whole encoder frame, and the frame of zeros after them.
 */
class Stream {
public:
    /**
     * A stream on `recognizer`, which outlives it and computes one of its calls at a time, decoded by the decoding of
     * decodings() named `decoding` in the transcript mode `mode` where `on` says, and where `boost` is not null, decoded
     * a second time from the same frames with its words boosted, as Haas-ASR decodes a stream with a vocabulary. The
     * boost's tree outlives the stream.
     */
    Stream(Recognizer & recognizer, const StreamEncoding & encoding, const std::string & decoding, int mode, DecodeOn on,
           std::vector<float> voiceprint = {}, StreamProgress progress = {}, const Boost * boost = nullptr);
    ~Stream();
    Stream(const Stream &) = delete;
    Stream & operator=(const Stream &) = delete;

    /** Takes the next `n` samples and computes the steps or chunks they complete. */
    void push(const float * samples, size_t n);

    /** Ends the audio and computes the rest. Audio too short for the frontend is refused naming "audio". */
    void end();

    /** The tokens decoded so far. */
    const Decoding & decoding() const { return decoding_->decoding(); }

    /** The tokens decoded so far with the words boosted, of a stream given a boost. */
    const Decoding & boosted() const;

    /** The samples pushed. */
    size_t samples() const { return samples_; }

    /** Whether the progress stopped the stream. */
    bool stopped() const { return stopped_; }

    /** What an encoding gives the stream: whether to compute the next step or chunk, and the rows it computed. */
    struct Sink {
        std::function<bool(size_t through)> next;
        std::function<void(const std::vector<float> & rows)> rows;
    };

    class Encoding;

private:
    std::unique_ptr<DecodingStream> decoding_, boosted_;
    std::unique_ptr<Encoding> encoding_;
    StreamProgress progress_;
    size_t samples_ = 0;
    bool stopped_ = false;
};

}  // namespace fastconformer
