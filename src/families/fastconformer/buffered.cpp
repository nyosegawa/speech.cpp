#include "buffered.h"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace fastconformer {

namespace {

/** The first frame of the chunk of frame `i`, before the buffer for the frames before `offset` (_chunk_start()). */
int64_t chunk_start(int64_t i, const PlacedWindow & w) {
    const int64_t chunk = w.window.chunk, shift = w.offset % chunk, from = i - shift;
    // Python's floor division, which rounds a negative quotient down.
    const int64_t floor = from >= 0 ? from / chunk : -((-from + chunk - 1) / chunk);
    return floor * chunk + shift;
}

int64_t visible_end(int64_t i, const PlacedWindow & w) {
    return chunk_start(i, w) + w.window.chunk - 1 + w.window.right;
}

}  // namespace

std::vector<float> attention_mask(int64_t t, const PlacedWindow & w) {
    std::vector<float> mask((size_t) (t * t), -std::numeric_limits<float>::infinity());
    for (int64_t i = 0; i < t; i++) {
        const int64_t first = std::max<int64_t>(0, chunk_start(i, w) - w.window.left), last = std::min(t - 1, visible_end(i, w));
        std::fill(mask.begin() + i * t + first, mask.begin() + i * t + last + 1, 0.0f);
    }
    return mask;
}

std::vector<float> taps_past_end(int64_t t, const PlacedWindow & w, int tap) {
    std::vector<float> past((size_t) std::max<int64_t>(0, t - tap), 0.0f);
    bool any = false;
    for (int64_t i = 0; i + tap < t; i++) {
        if (i + tap > visible_end(i, w)) {
            past[(size_t) i] = 1.0f;
            any = true;
        }
    }
    return any ? past : std::vector<float>();
}

BufferSteps::BufferSteps(const Window & w, size_t frame_samples)
    : frame_(frame_samples),
      left_((size_t) w.left * frame_samples),
      chunk_((size_t) w.chunk * frame_samples),
      right_((size_t) w.right * frame_samples) {
    if (w.chunk < 1 || w.left < 0 || w.right < 0) throw std::logic_error("a streaming window needs a chunk and no negative context");
}

std::optional<BufferStep> BufferSteps::next(size_t samples, bool ended) {
    // The samples the next step adds to the buffer: the first takes the right context as well.
    const size_t from = added_, unclamped = from + (from == 0 ? chunk_ + right_ : chunk_);
    if (done_ || from >= samples) return std::nullopt;
    // A step reaches the end of the audio, and is the last, once it adds what remains of it; until the audio has
    // ended, the step whose end has not been passed may be the last.
    const bool last = unclamped >= samples;
    if (last && !ended) return std::nullopt;
    const size_t total = samples + chunk_, most = left_ + chunk_ + right_;
    const size_t to = std::min(unclamped, total);
    kept_left_ += kept_chunk_;
    kept_right_ += to - from;
    if (to >= total) {
        kept_chunk_ = kept_right_;
        kept_right_ = 0;
    } else {
        kept_chunk_ = chunk_;
        kept_right_ -= chunk_;
    }
    const size_t size = kept_left_ + kept_chunk_ + kept_right_;
    kept_left_ -= size > most ? size - most : 0;
    BufferStep step;
    step.size = kept_left_ + kept_chunk_ + kept_right_;
    step.start = to - step.size;
    step.valid = samples > step.start ? std::min(samples - step.start, step.size) : 0;
    step.offset = (int64_t) (kept_left_ / frame_);
    step.last = last;
    added_ = to;
    done_ = last;
    return step;
}

std::vector<BufferStep> buffer_steps(size_t samples, const Window & w, size_t frame_samples) {
    BufferSteps steps(w, frame_samples);
    std::vector<BufferStep> out;
    while (const std::optional<BufferStep> step = steps.next(samples, true)) out.push_back(*step);
    return out;
}

}  // namespace fastconformer
