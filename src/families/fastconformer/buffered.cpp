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

std::vector<BufferStep> buffer_steps(size_t samples, const Window & w, size_t frame_samples) {
    if (w.chunk < 1 || w.left < 0 || w.right < 0) throw std::logic_error("a streaming window needs a chunk and no negative context");
    const size_t left = (size_t) w.left * frame_samples, chunk = (size_t) w.chunk * frame_samples, right = (size_t) w.right * frame_samples;
    const size_t total = samples + chunk, most = left + chunk + right;
    // The buffer's parts as ContextSize.add_frames_get_removed_() keeps them, and the audio not yet added.
    size_t kept_left = 0, kept_chunk = 0, kept_right = 0, rest = samples;
    std::vector<BufferStep> steps;
    for (size_t from = 0, to = std::min(chunk + right, total); from < total && rest > 0; from = to, to = std::min(to + chunk, total)) {
        const size_t added = to - from;
        const bool last = added >= rest;
        kept_left += kept_chunk;
        kept_right += added;
        if (to >= total) {
            kept_chunk = kept_right;
            kept_right = 0;
        } else {
            kept_chunk = chunk;
            kept_right -= chunk;
        }
        const size_t size = kept_left + kept_chunk + kept_right;
        kept_left -= size > most ? size - most : 0;
        BufferStep step;
        step.size = kept_left + kept_chunk + kept_right;
        step.start = to - step.size;
        step.valid = samples > step.start ? std::min(samples - step.start, step.size) : 0;
        step.offset = (int64_t) (kept_left / frame_samples);
        step.last = last;
        steps.push_back(step);
        rest -= last ? rest : added;
    }
    return steps;
}

}  // namespace fastconformer
