#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace fastconformer {

/**
 * A streaming window in encoder frames (StreamingContext in haas_asr/streaming.py): the frames of a chunk of `chunk`
 * frames see `left` frames before the chunk's start and `right` frames after its end.
 */
struct Window {
    int left = 0, chunk = 0, right = 0;
};

/** A window on a buffer whose chunks start at frame `offset` of it, and every `chunk` frames before and after. */
struct PlacedWindow {
    Window window;
    int64_t offset = 0;
};

/**
 * The attention mask of `t` frames under `w`, [t, t] row-major, a row for each query: 0 where frame i sees frame j,
 * from the start of its chunk less the left context to the end of its chunk plus the right context, and -inf
 * elsewhere (allowed_attention()).
 */
std::vector<float> attention_mask(int64_t t, const PlacedWindow & w);

/**
 * For each of the first t - `tap` frames, 1 where its convolution tap `tap` frames after it reads a frame past the
 * last one it sees under `w`, the end of its chunk plus the right context, and 0 elsewhere; empty where no frame's
 * does. The window subtracts those taps from the depthwise convolution (_dcc_correction()).
 */
std::vector<float> taps_past_end(int64_t t, const PlacedWindow & w, int tap);

/**
 * One step of Haas-ASR's buffered stream: the buffer's first sample and its samples, those of them that are audio,
 * where the samples of silence after the audio start, the encoder frames of its left context, after which the frames
 * it decodes start, and whether it is the step that decodes the rest of the audio.
 */
struct BufferStep {
    size_t start = 0, size = 0, valid = 0;
    int64_t offset = 0;
    bool last = false;
};

/**
 * The steps of a stream under `w`, at `frame_samples` samples an encoder frame, as _encoder_chunks() in
 * haas_asr/streaming.py takes them for one recording, taken one at a time as the audio arrives: the audio with a chunk
 * of silence after it, which NeMo's StreamingBatchedAudioBuffer fills a chunk at a time, the first time with the right
 * context as well, and keeps at most the left context, the chunk and the right context of; each step decodes `w.chunk`
 * frames after its left context, and the step whose buffer reaches the audio's end decodes the rest and is the last.
 *
 * A step before the last depends on the audio up to the end of its buffer alone, and is known to be one once audio
 * after that end has arrived; the last waits for the end of the audio. StreamSession in haas_asr/streaming.py takes the
 * same steps as audio is pushed.
 */
class BufferSteps {
public:
    BufferSteps(const Window & w, size_t frame_samples);

    /**
     * The next step of a stream of which `samples` samples have arrived, the whole audio where `ended` says so, or none
     * while it waits on more audio and after the last step.
     */
    std::optional<BufferStep> next(size_t samples, bool ended);

private:
    size_t frame_, left_, chunk_, right_;
    /** The buffer's parts as ContextSize.add_frames_get_removed_() keeps them, and the samples added to it. */
    size_t kept_left_ = 0, kept_chunk_ = 0, kept_right_ = 0, added_ = 0;
    bool done_ = false;
};

/** Every step of a stream of `samples` samples under `w` (BufferSteps). */
std::vector<BufferStep> buffer_steps(size_t samples, const Window & w, size_t frame_samples);

}  // namespace fastconformer
