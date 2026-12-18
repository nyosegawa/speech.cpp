#include "words-stream.h"

#include <algorithm>
#include <utility>

#include "recognizer.h"

namespace fastconformer {

WordsDecoding::WordsDecoding(Recognizer & recognizer, const std::string & decoding, int mode, DecodeOn on, Vocabulary vocabulary, bool guard)
    : recognizer_(recognizer),
      vocabulary_(std::move(vocabulary)),
      tree_(recognizer.words()->tree(vocabulary_)),
      boost_{tree_, vocabulary_.alpha()},
      plain_(recognizer.start_decoding(decoding, on, mode)),
      boosted_(recognizer.start_decoding(decoding, on, mode, &boost_)),
      guard_(vocabulary_, guard) {}

void WordsDecoding::hear(const float * samples, size_t n) {
    if (!speech_) unheard_.insert(unheard_.end(), samples, samples + n);
    taken_ += n;
}

void WordsDecoding::step(size_t through) {
    settle();
    // The step's buffer ends at `through`, past the audio for the last; once a step has heard speech, later ones are not
    // heard again.
    const size_t stop = std::min(through, taken_);
    if (!speech_ && stop > heard_) {
        const std::vector<float> piece(unheard_.begin(), unheard_.begin() + (std::ptrdiff_t) (stop - heard_));
        speech_ = has_speech(piece, recognizer_.words()->speech_rms(), (size_t) recognizer_.words()->speech_frame());
        unheard_.erase(unheard_.begin(), unheard_.begin() + (std::ptrdiff_t) (stop - heard_));
        if (speech_) unheard_ = {};
    }
    heard_ = std::max(heard_, stop);
    stepped_ = true;
}

void WordsDecoding::rows(const std::vector<float> & rows) {
    const size_t frames = rows.size() / (size_t) recognizer_.joint().hidden();
    plain_->push(rows.data(), frames);
    boosted_->push(rows.data(), frames);
}

void WordsDecoding::settle() {
    if (!stepped_) return;
    guard_.update(plain_text(), boosted_text(), speech_);
    stepped_ = false;
}

void WordsDecoding::end() {
    plain_->end();
    boosted_->end();
    guard_.finish(plain_text(), boosted_text(), speech_);
    stepped_ = false;
}

std::string WordsDecoding::plain_text() const { return words_text(recognizer_.detokenizer(), plain().ids); }

std::string WordsDecoding::boosted_text() const { return words_text(recognizer_.detokenizer(), boosted().ids); }

WordsStream::WordsStream(Recognizer & recognizer, const Window & window, const std::string & decoding, int mode, DecodeOn on,
                         std::vector<float> voiceprint, Vocabulary vocabulary, bool guard, StreamProgress progress)
    : words_(recognizer, decoding, mode, on, std::move(vocabulary), guard), progress_(std::move(progress)) {
    Stream::Sink sink{[this](size_t through) {
                          words_.settle();
                          stopped_ = stopped_ || (progress_ && !progress_(through));
                          if (!stopped_) words_.step(through);
                          return !stopped_;
                      },
                      [this](const std::vector<float> & rows) { words_.rows(rows); }};
    encoding_ = Stream::encode(recognizer, window, std::move(voiceprint), std::move(sink));
}

void WordsStream::push(const float * samples, size_t n) {
    if (stopped_) return;
    samples_ += n;
    words_.hear(samples, n);
    encoding_->push(samples, n);
    if (!stopped_) words_.settle();
}

void WordsStream::end() {
    if (stopped_) return;
    encoding_->end();
    if (!stopped_) words_.end();
}

}  // namespace fastconformer
