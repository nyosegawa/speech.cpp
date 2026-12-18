#pragma once

#include <memory>
#include <string>
#include <vector>

#include "library.h"
#include "request-options.h"
#include "transcript.h"

// A recognition of audio given a piece at a time (speech_transcription), as live transcription holds one for each
// utterance of a request that streams.

/**
 * Whether a request of `model` with `options` streams its audio: a recognition model that takes chunk_size_ms, where the
 * model has a default chunk (Nemotron 3.5 ASR Streaming) or `options` set one. A transcription of the same options then
 * ends with the request's recognition of the same audio. Haas-ja-v1.5's request without a chunk recognizes the whole
 * audio at once instead.
 */
bool streams(const speech_model * model, const std::vector<RequestOption> & options);

class Transcription {
public:
    /**
     * Starts a recognition of audio at `rate` on `model` with `options`, which streams(); the library's refusal throws a
     * Failure.
     */
    Transcription(speech_model * model, const std::vector<RequestOption> & options, int rate);

    /** The samples given so far. */
    size_t samples() const { return samples_; }

    /** Gives it the next `n` samples and returns the text settled so far; the library's refusal throws a Failure. */
    std::string push(const float * samples, size_t n);
    /** Ends the audio and returns the recognition of all of it; the library's refusal throws a Failure. */
    Transcript end();

private:
    std::unique_ptr<speech_transcription, decltype(&speech_transcription_free)> transcription_{nullptr, speech_transcription_free};
    size_t samples_ = 0;
};
