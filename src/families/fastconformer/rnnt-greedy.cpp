#include "rnnt-greedy.h"

#include <algorithm>
#include <memory>
#include <map>
#include <stdexcept>
#include <vector>

#include "decoder-step.h"

namespace fastconformer {

namespace {

/**
 * The frames of the first run after a token, and the longest run. Each graph costs a round trip to the device, and each
 * frame of a run past the token it finds an evaluation of the joint for nothing. In reazonspeech-nemo-v2's greedy
 * decoding of the 311 s input of the checks (3,891 frames, 931 tokens, 890 of them within 7 frames of the one before),
 * first runs of 8 frames take 1,008 graphs and 9,604 evaluations of the joint; first runs of 4 take 1,178 and 6,888,
 * of 16 take 975 and 16,908, and of 1 take 2,398 and 6,513 (2026-10-07). The longest run changes the graphs of
 * silence alone.
 */
constexpr int64_t kFirstRun = 8;
constexpr int64_t kLongestRun = 64;

}  // namespace

RnntGreedyDecoder::RnntGreedyDecoder(const ModelFile & m, const PredictionNetwork & prediction, const Joint & joint)
    : prediction_(prediction),
      joint_(joint),
      blank_((int) m.u32("fastconformer.decoder.blank_id")),
      max_symbols_(m.u32("fastconformer.decoder.rnnt.max_symbols")) {}

/** The decoding's state between pushes: where it is in the frames, the prediction network's, and the next run's length. */
class RnntGreedyDecoder::Stream : public DecodingStream {
public:
    Stream(const RnntGreedyDecoder & d, ggml_backend_t backend)
        : d_(d),
          backend_(backend),
          hidden_(d.joint_.hidden()),
          outputs_(d.joint_.outputs()),
          state_(d.prediction_.initial_state()),
          label_(d.blank_) {}

    void push(const float * projected, size_t frames, const DecodingProgress & progress) override {
        frames_.insert(frames_.end(), projected, projected + frames * (size_t) hidden_);
        available_ += (int64_t) frames;
        advance(progress);
    }

    void end(const DecodingProgress & progress) override { advance(progress); }

private:
    void advance(const DecodingProgress & progress) {
        while (!stopped_ && t_ < available_) {
            if (progress && !progress((double) t_ / (double) available_)) {
                stopped_ = true;
                break;
            }
            // The prediction for the last label and the joint at frames t to t + n - 1 with it, [outputs, n].
            const int64_t n = std::min(run_, available_ - t_);
            auto & step = runs_[n];
            if (!step) step = std::make_unique<DecoderStep>(d_.prediction_, d_.joint_, backend_, n);
            const auto at = frames_.begin() + (t_ - first_) * hidden_;
            step->compute(label_, state_, std::vector<float>(at, at + n * hidden_));
            decoding_.graphs++;
            step->logits(logits_);

            int64_t found = 0;
            int token = d_.blank_;
            for (; found < n; found++) {
                token = first_argmax(&logits_[(size_t) (found * outputs_)], outputs_);
                if (token != d_.blank_) break;
            }
            if (token == d_.blank_) {
                t_ += n;
                run_ = std::min(2 * run_, kLongestRun);
                continue;
            }
            t_ += found;
            decoding_.ids.push_back(token);
            decoding_.frames.push_back(t_);
            state_ = step->state();
            label_ = token;
            tokens_on_frame_ = t_ == last_token_frame_ ? tokens_on_frame_ + 1 : 1;
            last_token_frame_ = t_;
            if (tokens_on_frame_ >= d_.max_symbols_) t_++;
            run_ = kFirstRun;
        }
        // The frames before the one the decoding reads next are read no more.
        if (t_ - first_ > 1024) {
            const int64_t drop = std::min(t_, available_) - first_;
            frames_.erase(frames_.begin(), frames_.begin() + drop * hidden_);
            first_ += drop;
        }
    }

    const RnntGreedyDecoder & d_;
    ggml_backend_t backend_;
    int hidden_, outputs_;
    std::map<int64_t, std::unique_ptr<DecoderStep>> runs_;
    /** The frames from frame first_ on, of the available_ given. */
    std::vector<float> frames_;
    int64_t first_ = 0, available_ = 0;
    PredictionState state_;
    int32_t label_;
    int64_t t_ = 0, run_ = kFirstRun, last_token_frame_ = -1;
    uint32_t tokens_on_frame_ = 0;
    bool stopped_ = false;
    std::vector<float> logits_;
};

Decoding RnntGreedyDecoder::decode(const std::vector<float> & projected, ggml_backend_t backend, const DecodingProgress & progress) const {
    return decode_whole(projected, joint_.hidden(), backend, progress, nullptr);
}

std::unique_ptr<DecodingStream> RnntGreedyDecoder::start(ggml_backend_t backend, const Boost * boost) const {
    if (boost) throw std::logic_error("an RNN-T's greedy decoding boosts no words");
    return std::make_unique<Stream>(*this, backend);
}

}  // namespace fastconformer
