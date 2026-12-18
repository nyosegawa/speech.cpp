#include "tdt.h"

#include <algorithm>
#include <memory>
#include <stdexcept>

#include "error.h"
#include "decoder-step.h"

namespace fastconformer {

namespace {

using Allocator = std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)>;

Allocator new_allocator(ggml_backend_t backend) {
    Allocator a(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend)), &ggml_gallocr_free);
    if (!a) throw Error(Fault::OutOfMemory, "cannot create a graph allocator");
    return a;
}

}  // namespace

TdtDecoder::TdtDecoder(const ModelFile & m, const PredictionNetwork & prediction, const Joint & joint)
    : prediction_(prediction),
      joint_(joint),
      blank_((int) m.u32("fastconformer.decoder.blank_id")),
      durations_(m.i32_array("fastconformer.decoder.tdt.durations")),
      max_symbols_(m.u32("fastconformer.decoder.tdt.max_symbols")) {}

/** The decoding's state between pushes: where it is in the frames, the prediction network's, and the boosting tree's. */
class TdtDecoder::Stream : public DecodingStream {
public:
    Stream(const TdtDecoder & d, ggml_backend_t backend, const Boost * boost)
        : d_(d),
          backend_(backend),
          boost_(boost),
          hidden_(d.joint_.hidden()),
          step_(d.prediction_, d.joint_, backend, 1),
          joint_allocator_(new_allocator(backend)),
          boosted_((size_t) d.blank_),
          state_(d.prediction_.initial_state()),
          label_(d.blank_) {
        if (boost_) boost_->tree.advance(tree_state_, bonus_, reached_);
    }

    void push(const float * projected, size_t frames, const DecodingProgress & progress) override {
        frames_.insert(frames_.end(), projected, projected + frames * (size_t) hidden_);
        available_ += (int64_t) frames;
        advance(progress);
    }

    void end(const DecodingProgress & progress) override { advance(progress); }

private:
    std::vector<float> frame(int64_t t) const {
        const auto at = frames_.begin() + (t - first_) * hidden_;
        return std::vector<float>(at, at + hidden_);
    }

    /**
     * The argmax of the tokens and the blank; where it is a token and words are boosted, the argmax of the tokens'
     * logits plus alpha times their bonus, rounded as NeMo's float tensors round the product and then the sum, which a
     * contraction of the two into one fused multiply-add would not.
     */
    int32_t label_of(const float * out) {
        const int32_t label = first_argmax(out, d_.blank_ + 1);
        if (!boost_ || label == d_.blank_) return label;
        for (int i = 0; i < d_.blank_; i++) {
            const float scaled = bonus_[(size_t) i] * boost_->alpha;
            boosted_[(size_t) i] = out[i] + scaled;
        }
        return (int32_t) first_argmax(boosted_.data(), d_.blank_);
    }

    /**
     * Decodes while the frame the decoding reads next has come. Before a token is sought, the prediction network takes
     * the last label and the joint is evaluated at the current frame with its output, in one graph; after a blank, the
     * joint alone at the frame the blank's duration reaches, with the same prediction.
     */
    void advance(const DecodingProgress & progress) {
        while (!stopped_ && t_ < available_) {
            if (!seeking_) {
                if (progress && !progress((double) t_ / (double) available_)) {
                    stopped_ = true;
                    break;
                }
                step_.compute(label_, state_, frame(t_));
                decoding_.graphs++;
                state_ = step_.state();
                prediction_ = step_.prediction();
                step_.logits(out_);
                seeking_ = true;
            } else {
                Graph j(64);
                ggml_tensor * next = d_.joint_.build(j.ctx(), j.input(frame(t_), hidden_), j.input(prediction_, hidden_));
                j.output(next);
                j.compute(backend_, joint_allocator_.get());
                decoding_.graphs++;
                out_ = Graph::read(next);
            }
            const int32_t label = label_of(out_.data());
            int32_t duration = d_.durations_[(size_t) first_argmax(out_.data() + d_.blank_ + 1, (int) d_.durations_.size())];
            if (label == d_.blank_ && duration == 0) duration = 1;
            const int64_t label_frame = t_;
            t_ += duration;
            if (label == d_.blank_) continue;
            seeking_ = false;
            label_ = label;
            decoding_.ids.push_back(label);
            if (boost_) {
                tree_state_ = reached_[(size_t) label];
                boost_->tree.advance(tree_state_, bonus_, reached_);
            }
            decoding_.frames.push_back(label_frame);
            decoding_.durations.push_back(duration);
            tokens_on_frame_ = label_frame == last_token_frame_ ? tokens_on_frame_ + 1 : 1;
            last_token_frame_ = label_frame;
            // A token of duration 0 stays on its frame, which has come.
            if (t_ == label_frame && tokens_on_frame_ >= d_.max_symbols_) t_++;
        }
        // The frames before the one the decoding reads next are read no more.
        if (t_ - first_ > 1024) {
            const int64_t drop = std::min(t_, available_) - first_;
            frames_.erase(frames_.begin(), frames_.begin() + drop * hidden_);
            first_ += drop;
        }
    }

    const TdtDecoder & d_;
    ggml_backend_t backend_;
    const Boost * boost_;
    int hidden_;
    /** The step's graph and the joint's alone keep an allocator each, so that neither is planned again when the other runs. */
    DecoderStep step_;
    Allocator joint_allocator_;
    /** The tree's bonus of each token from its state, which the tokens emitted so far reached, and the state each leads to. */
    std::vector<float> bonus_, boosted_;
    std::vector<int32_t> reached_;
    int32_t tree_state_ = BoostingTree::kStart;
    /** The frames from frame first_ on, of the available_ given. */
    std::vector<float> frames_;
    int64_t first_ = 0, available_ = 0;
    PredictionState state_;
    /** The last token emitted, the blank before the first, which the next step feeds to the prediction network. */
    int32_t label_;
    /** Whether the decoding passes over blanks with prediction_, seeking a token at frame t_. */
    bool seeking_ = false, stopped_ = false;
    std::vector<float> prediction_, out_;
    int64_t t_ = 0, last_token_frame_ = -1;
    uint32_t tokens_on_frame_ = 0;
};

Decoding TdtDecoder::decode(const std::vector<float> & projected, ggml_backend_t backend, const DecodingProgress & progress) const {
    return decode_whole(projected, joint_.hidden(), backend, progress, nullptr);
}

Decoding TdtDecoder::decode(const std::vector<float> & projected, ggml_backend_t backend, const DecodingProgress & progress,
                            const Boost & boost) const {
    return decode_whole(projected, joint_.hidden(), backend, progress, &boost);
}

std::unique_ptr<DecodingStream> TdtDecoder::start(ggml_backend_t backend, const Boost * boost) const {
    if (boost && boost->tree.vocab_size() != blank_) throw std::logic_error("the boosting tree's vocabulary is not the model's");
    return std::make_unique<Stream>(*this, backend, boost);
}

}  // namespace fastconformer
