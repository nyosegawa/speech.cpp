#include "stream.h"

#include <algorithm>
#include <optional>
#include <stdexcept>
#include <utility>

namespace fastconformer {

/** The encoder's part of a stream, which passes the projected rows of each step or chunk to its sink. */
class Stream::Encoding {
public:
    virtual ~Encoding() = default;
    virtual void push(const float * samples, size_t n) = 0;
    virtual void end() = 0;
};

namespace {

/** Haas-ASR's buffered steps (BufferSteps), each decoding its chunk's frames after its left context, or the rest at the last. */
class BufferedEncoding : public Stream::Encoding {
public:
    BufferedEncoding(Recognizer & r, const Window & window, std::vector<float> voiceprint, Stream::Sink sink)
        : r_(r),
          window_(window),
          steps_(window, (size_t) r.frontend().hop_length() * (size_t) r.encoder().subsampling_factor()),
          voiceprint_(std::move(voiceprint)),
          sink_(std::move(sink)) {}

    void push(const float * samples, size_t n) override {
        audio_.insert(audio_.end(), samples, samples + n);
        received_ += n;
        run(false);
    }

    void end() override {
        // The first step's buffer holds the whole audio up to its chunk and right context, so that audio too short for
        // the frontend is refused before that step, as the end of a short stream computes every step.
        r_.frontend().check_length(received_);
        run(true);
    }

private:
    void run(bool ended) {
        // The buffers of the steps after one start no earlier than its own. The audio before the last step's buffer goes
        // once the steps the audio allows have run, since dropping it at every step would move the rest of a whole
        // recording each time.
        size_t start = first_;
        while (const std::optional<BufferStep> step = steps_.next(received_, ended)) {
            if (!sink_.next(step->start + step->size)) return;
            compute(*step);
            start = step->start;
        }
        audio_.erase(audio_.begin(), audio_.begin() + (ptrdiff_t) (start - first_));
        first_ = start;
    }

    void compute(const BufferStep & step) {
        const NemoFrontend & frontend = r_.frontend();
        const Encoder & encoder = r_.encoder();
        if (step.start < first_) throw std::logic_error("a buffered step starts before the audio the stream holds");
        const auto from = audio_.begin() + (ptrdiff_t) (step.start - first_);
        const std::vector<float> audio(from, from + (ptrdiff_t) step.valid);
        const int64_t frames = frontend.frames(audio.size());
        // calc_length() of no frames is none, where the C++ formula's division rounds toward zero.
        const int64_t t = frames > 0 ? encoder.subsampled_frames(frames) : 0;
        // NeMo's last step decodes what its encoder gives after the left context, which may be nothing.
        const int64_t decoded = step.last ? t - step.offset : window_.chunk;
        if (decoded <= 0) return;
        if (step.offset + decoded > t) throw std::logic_error("a buffered step decodes frames its buffer does not give");
        Graph g;
        const PlacedWindow placed{window_, step.offset};
        ggml_tensor * encoded = encoder.build(g, frontend.features(audio), frames, nullptr, voiceprint_, &placed);
        encoded = ggml_view_2d(g.ctx(), encoded, encoded->ne[0], decoded, encoded->nb[1], (size_t) step.offset * encoded->nb[1]);
        r_.compute(g, r_.project(g.ctx(), encoded), rows_);
        sink_.rows(rows_);
    }

    Recognizer & r_;
    Window window_;
    BufferSteps steps_;
    std::vector<float> voiceprint_;
    Stream::Sink sink_;
    /** The audio from sample first_ on, of the received_ pushed. */
    std::vector<float> audio_;
    size_t first_ = 0, received_ = 0;
    std::vector<float> rows_;
};

/**
 * A cache-aware streaming model's chunks (Encoder::chunk_at()), each with the encoder's caches of the chunks before it
 * and the language prompt, from the frames of features computed as their samples arrive.
 */
class ChunkedEncoding : public Stream::Encoding {
public:
    ChunkedEncoding(Recognizer & r, const Streaming & streaming, Stream::Sink sink)
        : r_(r), streaming_(streaming), caches_(r.encoder().caches()), sink_(std::move(sink)) {
        caches_->reset();
    }

    void push(const float * samples, size_t n) override {
        heard(samples, n);
        compute_frames(false);
        run(false);
    }

    void end() override {
        // Recognizer::heard(): zeros up to a whole encoder frame, which the pre-emphasis takes as samples of the audio.
        const size_t frame = (size_t) r_.frontend().hop_length() * (size_t) r_.encoder().subsampling_factor();
        const std::vector<float> zeros((received_ + frame - 1) / frame * frame - received_, 0.0f);
        heard(zeros.data(), zeros.size());
        r_.frontend().check_length(received_);
        compute_frames(true);
        // Recognizer::features(): the frame of zeros NeMo's preprocessor gives past the audio.
        features_.resize(features_.size() + (size_t) r_.frontend().mels(), 0.0f);
        computed_++;
        run(true);
    }

private:
    void heard(const float * samples, size_t n) {
        if (n == 0) return;
        const size_t at = x_.size();
        x_.resize(at + n);
        r_.frontend().preemphasize(samples, n, received_ == 0, last_, x_.data() + at);
        last_ = samples[n - 1];
        received_ += n;
    }

    /** Computes the frames of features whose windows the samples received hold, or, once they have ended, every frame. */
    void compute_frames(bool ended) {
        const NemoFrontend & frontend = r_.frontend();
        const int hop = frontend.hop_length(), mels = frontend.mels();
        const int64_t received = (int64_t) received_, reach = frontend.window_end(0);
        const int64_t target = ended ? frontend.frames(received_) : received >= reach ? (received - reach) / hop + 1 : 0;
        if (target > computed_) {
            std::vector<double> mel((size_t) ((target - computed_) * mels));
            frontend.log_mel(x_.data(), x_first_, received, computed_, target - computed_, mel.data());
            // NemoFrontend::features() of a frontend that does not normalize.
            for (double v : mel) features_.push_back((float) v);
            computed_ = target;
        }
        // The next frame's window starts n_fft / 2 before its centre.
        const int64_t keep = std::max<int64_t>(computed_ * hop - reach, 0);
        if (keep > x_first_) {
            x_.erase(x_.begin(), x_.begin() + (keep - x_first_));
            x_first_ = keep;
        }
    }

    void run(bool ended) {
        const Encoder & encoder = r_.encoder();
        const int64_t mels = r_.frontend().mels();
        int64_t keep = features_first_;
        while (const std::optional<ChunkInput> chunk = encoder.chunk_at(at_, computed_, streaming_.chunk_frames, ended)) {
            if (!sink_.next((size_t) ((chunk->start + chunk->fresh) * r_.frontend().hop_length()))) return;
            Graph g;
            ggml_tensor * encoded = encoder.build_chunk(g, features_, features_first_, *chunk, *caches_);
            r_.compute(g, r_.project(g.ctx(), encoder.prompt(g.ctx(), encoded, streaming_.prompt)), rows_);
            sink_.rows(rows_);
            at_ += chunk->fresh;
            // Every chunk after the first repeats as many frames before it, which the next one repeats as well.
            keep = std::max(keep, chunk->cached > 0 ? std::max<int64_t>(at_ - chunk->cached, 0) : int64_t(0));
        }
        // Dropped once the chunks the frames allow have run, since dropping them at every chunk would move the rest of a
        // whole recording's features each time.
        if (keep > features_first_) {
            features_.erase(features_.begin(), features_.begin() + (keep - features_first_) * mels);
            features_first_ = keep;
        }
    }

    Recognizer & r_;
    Streaming streaming_;
    std::unique_ptr<EncoderCaches> caches_;
    Stream::Sink sink_;
    /** The pre-emphasized samples from sample x_first_ on, of the received_ heard, and the last sample heard. */
    std::vector<float> x_;
    int64_t x_first_ = 0;
    size_t received_ = 0;
    float last_ = 0.0f;
    /** The frames of features from frame features_first_ on, of the computed_ computed, and the first frame of the next chunk. */
    std::vector<float> features_;
    int64_t features_first_ = 0, computed_ = 0, at_ = 0;
    std::vector<float> rows_;
};

}  // namespace

Stream::Stream(Recognizer & recognizer, const StreamEncoding & encoding, const std::string & decoding, int mode, DecodeOn on,
               std::vector<float> voiceprint, StreamProgress progress, const Boost * boost)
    : decoding_(recognizer.start_decoding(decoding, on, mode)),
      boosted_(boost ? recognizer.start_decoding(decoding, on, mode, boost) : nullptr),
      progress_(std::move(progress)) {
    const int width = recognizer.joint().hidden();
    Sink sink{[this](size_t through) {
                  stopped_ = stopped_ || (progress_ && !progress_(through));
                  return !stopped_;
              },
              [this, width](const std::vector<float> & rows) {
                  decoding_->push(rows.data(), rows.size() / (size_t) width);
                  if (boosted_) boosted_->push(rows.data(), rows.size() / (size_t) width);
              }};
    if (const Window * window = std::get_if<Window>(&encoding)) {
        encoding_ = std::make_unique<BufferedEncoding>(recognizer, *window, std::move(voiceprint), std::move(sink));
    } else {
        if (!voiceprint.empty()) throw std::logic_error("a cache-aware stream follows no speaker");
        encoding_ = std::make_unique<ChunkedEncoding>(recognizer, std::get<Streaming>(encoding), std::move(sink));
    }
}

Stream::~Stream() = default;

void Stream::push(const float * samples, size_t n) {
    if (stopped_) return;
    samples_ += n;
    encoding_->push(samples, n);
}

void Stream::end() {
    if (stopped_) return;
    encoding_->end();
    if (stopped_) return;
    decoding_->end();
    if (boosted_) boosted_->end();
}

const Decoding & Stream::boosted() const {
    if (!boosted_) throw std::logic_error("a stream given no boost has no boosted decoding");
    return boosted_->decoding();
}

}  // namespace fastconformer
