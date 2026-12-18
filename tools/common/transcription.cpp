#include "transcription.h"

#include <algorithm>

bool streams(const speech_model * model, const std::vector<RequestOption> & options) {
    const ModelInfo info = model_info(model);
    if (speech_model_info_task(info.get()) != SPEECH_TASK_RECOGNITION || !speech_model_info_takes(info.get(), SPEECH_OPT_CHUNK_SIZE_MS)) return false;
    return speech_model_info_option_has_default(info.get(), SPEECH_OPT_CHUNK_SIZE_MS) ||
           std::any_of(options.begin(), options.end(), [](const RequestOption & o) { return o.option == SPEECH_OPT_CHUNK_SIZE_MS; });
}

Transcription::Transcription(speech_model * model, const std::vector<RequestOption> & options, int rate) {
    const Request request = new_request(model);
    apply_options(request.get(), options);
    speech_transcription * raw = nullptr;
    check(speech_transcription_start(request.get(), rate, &raw));
    transcription_.reset(raw);
}

std::string Transcription::push(const float * samples, size_t n) {
    check(speech_transcription_push(transcription_.get(), samples, n));
    samples_ += n;
    return speech_transcription_text(transcription_.get());
}

Transcript Transcription::end() {
    check(speech_transcription_end(transcription_.get()));
    return transcript_of(speech_transcription_result(transcription_.get()), false);
}
