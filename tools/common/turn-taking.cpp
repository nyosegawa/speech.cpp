#include "turn-taking.h"

#include <exception>
#include <memory>

#include "failure.h"
#include "json.h"

namespace {

template <size_t N>
std::string probabilities(const float (&values)[N]) {
    std::string out = "[";
    for (size_t i = 0; i < N; ++i) out += (i ? "," : "") + json_number(values[i]);
    return out + "]";
}

void check_channel(const Wav & wav, const std::string & field) {
    if (wav.channels != 1 || wav.sample_rate != 16000 || wav.samples.empty()) {
        throw Failure(speech_status_name(SPEECH_ERROR_INVALID_ARGUMENT), field, field + " must be a nonempty mono WAVE file at 16000 Hz");
    }
}

struct Receiver {
    const std::function<bool(const speech_turn_frame &)> & receive;
    std::exception_ptr failure;

    static int frame(const speech_turn_frame * frame, void * data) {
        auto & self = *static_cast<Receiver *>(data);
        try {
            return self.receive(*frame) ? 0 : 1;
        } catch (...) {
            self.failure = std::current_exception();
            return 1;
        }
    }
};

}  // namespace

std::string turn_frame_json(const speech_turn_frame & frame) {
    return "{\"time_sec\":" + json_number(frame.time_sec) + ",\"p_now\":" + probabilities(frame.p_now) +
           ",\"p_future\":" + probabilities(frame.p_future) + ",\"vad\":" + probabilities(frame.vad) +
           ",\"p_bins\":[" + probabilities(frame.p_bins[0]) + "," + probabilities(frame.p_bins[1]) +
           "],\"p_bins_now\":" + probabilities(frame.p_bins_now) + ",\"p_bins_future\":" + probabilities(frame.p_bins_future) + "}";
}

void check_turn_audio(const Wav & a, const Wav & b) {
    check_channel(a, "file_a");
    check_channel(b, "file_b");
    if (a.samples.size() != b.samples.size()) {
        throw Failure(speech_status_name(SPEECH_ERROR_INVALID_ARGUMENT), "file_b",
                      "file_a and file_b must have the same number of samples; align the two recordings and include each speaker's silence");
    }
}

speech_status predict_turns(const speech_request * request, const Wav & a, const Wav & b,
                            const std::function<bool(const speech_turn_frame &)> & receive) {
    Receiver receiver{receive, nullptr};
    speech_turn * raw = nullptr;
    check(speech_turn_start(request, Receiver::frame, &receiver, &raw));
    std::unique_ptr<speech_turn, decltype(&speech_turn_free)> turn(raw, speech_turn_free);
    const auto status = speech_turn_push(raw, a.samples.data(), b.samples.data(), a.samples.size());
    if (receiver.failure) std::rethrow_exception(receiver.failure);
    if (check(status) == SPEECH_CANCELLED) return SPEECH_CANCELLED;
    return check(speech_turn_end(raw));
}
