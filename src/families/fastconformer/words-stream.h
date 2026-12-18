#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

#include "boosting.h"
#include "guard.h"
#include "stream.h"
#include "vocabulary.h"

namespace fastconformer {

/**
 * What Haas-ASR's buffered stream with a custom vocabulary (StreamSession with a vocabulary in haas_asr/streaming.py)
 * does with each step's frames: decodes them without and with the words, and has a StreamGuard settle a text that only
 * grows from the two decodings so far and whether the audio heard up to the end of the step's buffer has had speech,
 * has_speech() of the samples since the last step heard until a step finds it. The end settles the rest, and gives the
 * text Haas-ASR's transcribe_streaming() gives the whole audio with the vocabulary. It takes the samples, the steps and
 * their rows from a stream's encoding (Stream::encode()), so that one encoding may feed several.
 */
class WordsDecoding {
public:
    /**
     * Decodings by the decoding of decodings() named `decoding` in the transcript mode `mode` where `on` says, with the
     * words of `vocabulary` boosted at its alpha and, where `guard` is set, guarded. `recognizer` outlives them.
     */
    WordsDecoding(Recognizer & recognizer, const std::string & decoding, int mode, DecodeOn on, Vocabulary vocabulary, bool guard);
    WordsDecoding(const WordsDecoding &) = delete;
    WordsDecoding & operator=(const WordsDecoding &) = delete;

    /** Takes the next `n` samples, before the encoding does. */
    void hear(const float * samples, size_t n);

    /** Before the step whose buffer ends at sample `through`: settles the step before it and hears the audio up to there. */
    void step(size_t through);

    /** Decodes the rows of the step, [frames, hidden] row-major. */
    void rows(const std::vector<float> & rows);

    /** Settles the texts after the last step, where a step has run since the last settled. */
    void settle();

    /** Ends the decodings, once the encoding has ended, and settles the rest. */
    void end();

    /** The text settled so far, with the words in their written forms. */
    const std::string & text() const { return guard_.text(); }

    /** The tokens of each decoding so far, without and with the words. */
    const Decoding & plain() const { return plain_->decoding(); }
    const Decoding & boosted() const { return boosted_->decoding(); }

    /** The text of each decoding so far, stripped as Haas-ASR strips it. */
    std::string plain_text() const;
    std::string boosted_text() const;

    /** Whether the audio the steps have heard has speech. */
    bool speech() const { return speech_; }

private:
    Recognizer & recognizer_;
    Vocabulary vocabulary_;
    BoostingTree tree_;
    Boost boost_;
    std::unique_ptr<DecodingStream> plain_, boosted_;
    StreamGuard guard_;
    /** The samples taken after the heard_ the steps have heard, kept until one has speech. */
    std::vector<float> unheard_;
    size_t heard_ = 0, taken_ = 0;
    bool speech_ = false;
    /** Whether a step ran that the guard has not settled. */
    bool stepped_ = false;
};

/** A buffered stream with a custom vocabulary: a stream's encoding under a window, whose steps a WordsDecoding takes. */
class WordsStream {
public:
    /**
     * A stream on `recognizer` under `window`, decoded as WordsDecoding says, telling `progress` of each step as Stream
     * does.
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
    const std::string & text() const { return words_.text(); }

    /** The samples pushed. */
    size_t samples() const { return samples_; }

    /** Whether the progress stopped the stream. */
    bool stopped() const { return stopped_; }

private:
    WordsDecoding words_;
    StreamProgress progress_;
    size_t samples_ = 0;
    bool stopped_ = false;
    std::unique_ptr<Stream::Encoding> encoding_;
};

}  // namespace fastconformer
