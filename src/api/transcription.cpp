#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "api.h"
#include "resample.h"
#include "speech.h"

// Recognitions of audio that arrives a piece at a time: the options of a request checked once, each push resampled to
// the model's rate and given to the family's stream while the model is held, the settled text read as it grows, and the
// result made once the audio has ended.

struct speech_transcription {
    speech_transcription(speech_model * model, ResampleStream resampler, std::unique_ptr<TranscriptionStream> stream)
        : model(model), resampler(std::move(resampler)), stream(std::move(stream)) {}

    speech_model * model;
    ResampleStream resampler;
    std::unique_ptr<TranscriptionStream> stream;
    /** Whether a push or the end failed, leaving the stream part of the way through. */
    bool failed = false;
    std::vector<float> resampled;
    /** The result, once the audio has ended. */
    std::unique_ptr<speech_result> result;
};

namespace {

/** Throws unless the transcription takes more audio. */
void require_open(const speech_transcription & transcription) {
    if (transcription.failed) {
        throw ApiError(SPEECH_ERROR_INVALID_ARGUMENT, "the transcription failed in an earlier call and takes no more audio; free it and start a new one");
    }
    if (transcription.result) throw ApiError(SPEECH_ERROR_INVALID_ARGUMENT, "the transcription has ended; start a new one for more audio");
}

/** Runs `body` on the transcription's stream while the model is held, marking the transcription failed when it throws. */
template <typename Body>
void feed(speech_transcription & transcription, Body && body) {
    std::lock_guard<std::mutex> lock(transcription.model->busy);
    try {
        transcription.resampled.clear();
        body();
    } catch (...) {
        transcription.failed = true;
        throw;
    }
}

}  // namespace

extern "C" {

speech_status speech_transcription_start(const speech_request * request, int sample_rate, speech_transcription ** transcription) {
    if (transcription) *transcription = nullptr;
    return guarded([&] {
        require(request, "request");
        require(transcription, "transcription");
        const FileInfo & file = *request->model->file;
        if (file.family->task != SPEECH_TASK_RECOGNITION) {
            throw ApiError(SPEECH_ERROR_UNSUPPORTED, file.identity.name + " is a model of speech " + task_name(file.family->task) +
                                                         " and recognizes no speech; use " + call_of(file.family->task));
        }
        if (!file.spec(SPEECH_OPT_CHUNK_SIZE_MS)) {
            throw ApiError(SPEECH_ERROR_UNSUPPORTED, file.identity.name +
                                                         " recognizes the whole of its audio at once and takes none a piece at a time; run "
                                                         "speech_transcribe() on a request with all of it");
        }
        if (!request->audio.empty()) {
            throw ApiError(SPEECH_ERROR_INVALID_ARGUMENT,
                           "the request has audio, which a recognition of audio given a piece at a time leaves unused; give the audio to "
                           "speech_transcription_push(), or run speech_transcribe() on the request",
                           "audio");
        }
        const RequestValues values = run_values(*request);
        std::optional<ResampleStream> resampler;
        try {
            resampler.emplace(sample_rate, file.sample_rate);
        } catch (const std::invalid_argument & e) {
            throw ApiError(SPEECH_ERROR_INVALID_ARGUMENT, e.what(), "audio");
        }
        std::unique_ptr<TranscriptionStream> stream;
        {
            std::lock_guard<std::mutex> lock(request->model->busy);
            stream = request->model->engine->start_transcription(values);
        }
        *transcription = new speech_transcription(request->model, std::move(*resampler), std::move(stream));
        return SPEECH_OK;
    });
}

void speech_transcription_free(speech_transcription * transcription) {
    delete transcription;
}

speech_status speech_transcription_push(speech_transcription * transcription, const float * samples, size_t n_samples) {
    return guarded([&] {
        require(transcription, "transcription");
        if (n_samples > 0) require(samples, "samples", "audio");
        require_open(*transcription);
        feed(*transcription, [&] {
            transcription->resampler.push(samples, n_samples, transcription->resampled);
            transcription->stream->push(transcription->resampled.data(), transcription->resampled.size());
        });
        return SPEECH_OK;
    });
}

speech_status speech_transcription_end(speech_transcription * transcription) {
    return guarded([&] {
        require(transcription, "transcription");
        require_open(*transcription);
        feed(*transcription, [&] {
            transcription->resampler.end(transcription->resampled);
            transcription->stream->push(transcription->resampled.data(), transcription->resampled.size());
            transcription->stream->end();
        });
        auto result = std::make_unique<speech_result>();
        result->task = SPEECH_TASK_RECOGNITION;
        put_recognized(*result, transcription->stream->recognized());
        transcription->result = std::move(result);
        return SPEECH_OK;
    });
}

const char * speech_transcription_text(const speech_transcription * transcription) {
    return transcription ? transcription->stream->text().c_str() : nullptr;
}

const speech_result * speech_transcription_result(const speech_transcription * transcription) {
    return transcription ? transcription->result.get() : nullptr;
}

}  // extern "C"
