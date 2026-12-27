#pragma once

#include "backbone.h"
#include "input.h"
#include "stream.h"

namespace zonos3 {

struct Transcript {
    Ids tokens;
    std::string text;
    bool limited;
};

/** Transcribes one window of 44.1 kHz mono audio using the native engine's greedy text sampler. */
Transcript transcribe(const ModelFile & m, ggml_backend_t backend, const std::vector<float> & pcm,
                      const std::string & instruction, const std::string & earlier, bool speakers, bool pauses, const std::function<bool()> & stopped = {});

/** A live recognition retains one decoder and encodes each new audio chunk independently. */
class StreamingASR {
public:
    StreamingASR(const ModelFile & m, ggml_backend_t backend, const std::string & instructions,
                 const std::string & earlier, int chunk_ms);
    /** Feeds complete chunks while retaining enough samples for the last one. */
    void push(const float * samples, size_t count, const std::function<bool()> & stopped = {});
    /** Decodes the remaining audio and flushes any incomplete UTF-8 character. */
    void end(const std::function<bool()> & stopped = {});
    const std::string & text() const { return transcript_; }
    bool limited() const { return program_.state() == State::Limit; }

private:
    Text text_;
    LiveTranscript program_;
    Input input_;
    Ids prefix_, choices_;
    Backbone net_;
    size_t chunk_;
    std::vector<float> pending_;
    std::string transcript_;
    void feed(size_t count, bool final, const std::function<bool()> & stopped);
};

}  // namespace zonos3
