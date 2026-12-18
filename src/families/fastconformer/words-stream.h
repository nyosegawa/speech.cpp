#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "boosting.h"
#include "guard.h"
#include "stream.h"
#include "vocabulary.h"

namespace fastconformer {

/**
 * Haas-ASR's buffered stream with a custom vocabulary (StreamSession with a vocabulary in haas_asr/streaming.py): each
 * step decodes its frames without and with the words, from one encoder pass, and a StreamGuard settles a text that only
 * grows from the two decodings so far and whether the audio heard up to the end of the step's buffer has had speech,
 * has_speech() of the samples since the last step heard until a step finds it. The end settles the rest, and gives the
 * text Haas-ASR's transcribe_streaming() gives the whole audio with the vocabulary.
 */
class WordsStream {
public:
    /**
     * A stream of Stream's on `recognizer` under `window`, with the words of `vocabulary` boosted at its alpha and, where
     * `guard` is set, guarded, telling `progress` of each step as Stream does.
     */
    WordsStream(Recognizer & recognizer, const Window & window, const std::string & decoding, int mode, DecodeOn on, std::vector<float> voiceprint,
                Vocabulary vocabulary, bool guard, StreamProgress progress = {});
    WordsStream(const WordsStream &) = delete;
    WordsStream & operator=(const WordsStream &) = delete;

    /** Takes the next `n` samples, computes the steps they complete, and settles what it can. */
    void push(const float * samples, size_t n);

    /** Ends the audio, computes the rest and settles it. */
    void end();

    /** The text settled so far, with the words in their written forms. */
    const std::string & text() const { return guard_.text(); }

    /** The samples pushed. */
    size_t samples() const { return stream_.samples(); }

    /** Whether the progress stopped the stream. */
    bool stopped() const { return stream_.stopped(); }

    /** The text of each decoding so far, without and with the words, stripped as Haas-ASR strips it. */
    std::string plain() const;
    std::string boosted() const;

    /** Whether the audio the steps have heard has speech. */
    bool speech() const { return speech_; }

private:
    /** Before the step whose buffer ends at sample `through`: settles the step before it and hears the audio up to there. */
    bool before_step(size_t through);
    /** Settles the texts after the last step. */
    void settle();

    Recognizer & recognizer_;
    Vocabulary vocabulary_;
    BoostingTree tree_;
    Boost boost_;
    StreamGuard guard_;
    StreamProgress progress_;
    /** The samples pushed after the heard_ the steps have heard, kept until one has speech. */
    std::vector<float> unheard_;
    size_t heard_ = 0, pushed_ = 0;
    bool speech_ = false;
    /** Whether a step ran that the guard has not settled. */
    bool stepped_ = false;
    Stream stream_;
};

}  // namespace fastconformer
