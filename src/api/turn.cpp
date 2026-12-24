#include "api.h"

#include <algorithm>
#include <cmath>
#include <memory>
#include <mutex>
#include <vector>

struct speech_turn {
    speech_model * model;
    speech_turn_callback callback;
    void * data;
    std::unique_ptr<TurnStream> stream;
    std::vector<float> a, b;
    size_t used = 0;
    bool closed = false;

    void check_open() const {
        if (closed) throw ApiError(SPEECH_ERROR_INVALID_ARGUMENT, "the turn-taking stream has closed; start a new one");
    }
};

extern "C" {

speech_status speech_turn_start(const speech_request * request, speech_turn_callback callback, void * data, speech_turn ** out) {
    if (out) *out = nullptr;
    return guarded([&] {
        require(request, "request");
        require(out, "turn");
        if (!callback) throw ApiError(SPEECH_ERROR_INVALID_ARGUMENT, "on_frame is NULL; supply a turn-taking callback");
        const FileInfo & file = *request->model->file;
        if (file.family->task != SPEECH_TASK_TURN_TAKING) {
            throw ApiError(SPEECH_ERROR_UNSUPPORTED, file.identity.name + " cannot predict turn taking; use " + call_of(file.family->task));
        }
        if (!request->audio.empty()) throw ApiError(SPEECH_ERROR_INVALID_ARGUMENT, "give both channels to speech_turn_push() instead of request audio", "audio");
        run_values(*request);
        auto turn = std::make_unique<speech_turn>();
        turn->model = request->model;
        turn->callback = callback;
        turn->data = data;
        turn->a.resize((size_t) file.described.frame_samples);
        turn->b.resize(turn->a.size());
        std::lock_guard<std::mutex> lock(turn->model->busy);
        turn->stream = turn->model->engine->start_turn();
        *out = turn.release();
        return SPEECH_OK;
    });
}

speech_status speech_turn_push(speech_turn * turn, const float * a, const float * b, size_t n) {
    return guarded([&] {
        require(turn, "turn");
        turn->check_open();
        turn->closed = true;
        if (n > turn->a.max_size()) {
            throw ApiError(SPEECH_ERROR_INVALID_ARGUMENT, "sample count exceeds the maximum channel length; push shorter blocks", "audio");
        }
        if (n) {
            require(a, "a", "audio");
            require(b, "b", "audio");
        }
        for (size_t i = 0; i < n; ++i) {
            if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
                throw ApiError(SPEECH_ERROR_INVALID_ARGUMENT, "channel " + std::string(std::isfinite(a[i]) ? "b" : "a") +
                               " has a non-finite sample at " + std::to_string(i) + "; supply finite audio", "audio");
            }
        }
        std::lock_guard<std::mutex> lock(turn->model->busy);
        while (n) {
            const size_t take = std::min(n, turn->a.size() - turn->used);
            std::copy_n(a, take, turn->a.data() + turn->used);
            std::copy_n(b, take, turn->b.data() + turn->used);
            a += take;
            b += take;
            n -= take;
            turn->used += take;
            if (turn->used == turn->a.size()) {
                const auto frame = turn->stream->predict(turn->a.data(), turn->b.data());
                if (turn->callback(&frame, turn->data)) return SPEECH_CANCELLED;
                turn->used = 0;
            }
        }
        turn->closed = false;
        return SPEECH_OK;
    });
}

speech_status speech_turn_end(speech_turn * turn) {
    return guarded([&] {
        require(turn, "turn");
        turn->check_open();
        turn->closed = true;
        return SPEECH_OK;
    });
}

void speech_turn_free(speech_turn * turn) {
    delete turn;
}

}  // extern "C"
