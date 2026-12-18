#include "words-stream.h"

#include <algorithm>
#include <utility>

#include "recognizer.h"

namespace fastconformer {

WordsStream::WordsStream(Recognizer & recognizer, const Window & window, const std::string & decoding, int mode, DecodeOn on,
                         std::vector<float> voiceprint, Vocabulary vocabulary, bool guard, StreamProgress progress)
    : recognizer_(recognizer),
      vocabulary_(std::move(vocabulary)),
      tree_(recognizer.words()->tree(vocabulary_)),
      boost_{tree_, vocabulary_.alpha()},
      guard_(vocabulary_, guard),
      progress_(std::move(progress)),
      stream_(recognizer, window, decoding, mode, on, std::move(voiceprint), [this](size_t through) { return before_step(through); }, &boost_) {}

void WordsStream::push(const float * samples, size_t n) {
    if (stream_.stopped()) return;
    if (!speech_) unheard_.insert(unheard_.end(), samples, samples + n);
    pushed_ += n;
    stream_.push(samples, n);
    if (stepped_ && !stream_.stopped()) settle();
}

void WordsStream::end() {
    stream_.end();
    if (stream_.stopped()) return;
    guard_.finish(plain(), boosted(), speech_);
    stepped_ = false;
}

bool WordsStream::before_step(size_t through) {
    if (stepped_) settle();
    if (progress_ && !progress_(through)) return false;
    // The step's buffer ends at `through`, past the audio for the last; once a step has heard speech, later ones are not
    // heard again.
    const size_t stop = std::min(through, pushed_);
    if (!speech_ && stop > heard_) {
        const std::vector<float> piece(unheard_.begin(), unheard_.begin() + (std::ptrdiff_t) (stop - heard_));
        speech_ = has_speech(piece, recognizer_.words()->speech_rms(), (size_t) recognizer_.words()->speech_frame());
        unheard_.erase(unheard_.begin(), unheard_.begin() + (std::ptrdiff_t) (stop - heard_));
        if (speech_) unheard_ = {};
    }
    heard_ = std::max(heard_, stop);
    stepped_ = true;
    return true;
}

void WordsStream::settle() {
    guard_.update(plain(), boosted(), speech_);
    stepped_ = false;
}

std::string WordsStream::plain() const { return words_text(recognizer_.detokenizer(), stream_.decoding().ids); }

std::string WordsStream::boosted() const { return words_text(recognizer_.detokenizer(), stream_.boosted().ids); }

}  // namespace fastconformer
