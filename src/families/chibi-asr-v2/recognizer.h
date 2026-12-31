#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "encoder.h"
#include "energy-split.h"
#include "fillers.h"
#include "frontend.h"
#include "model-file.h"
#include "search.h"
#include "stateless-transducer.h"
#include "stream.h"

namespace chibi_asr_v2 {

/** How the encoder hears the audio: a whole utterance at once, or 320 ms at a time as it comes. */
enum class Context { Whole, Stream };

/** What the development sets chose for a beam width: 1, greedy search, and those of beam search. */
struct Width {
    int beam;
    /** The penalty of the blank in each context. */
    float penalty_stream, penalty_whole;
    /** The bonus of each token of a word, 0 for a width they chose none for. */
    float word_score;
};

/** The widths of a model file, greedy search first (chibi-asr-v2.decoder.beam_sizes and what stands beside it). */
std::vector<Width> widths(const ModelFile & m);

/** What a request asks of a recognition. */
struct Request {
    /** A width of widths(). */
    int beam = 1;
    /** The words to prefer, or null. */
    std::shared_ptr<const Words> words;
    /** Whether the text keeps its fillers (ShownTokens). */
    bool fillers = true;
    DecodeOn on = DecodeOn::Device;
};

/** What a recognition found: the text, and each of its tokens' text and the seconds of the frame it was emitted on. */
struct Recognition {
    std::string text;
    std::vector<std::string> token_texts;
    std::vector<double> starts;
};

/** Told the fraction of the audio recognized; answering false stops the recognition. */
using Progress = std::function<bool(double done)>;

class Stream;

/** chibi-asr-v2 from audio to text on one backend. */
class Recognizer {
public:
    /**
     * Loads the model at `path` onto `backend`; `threads` threads compute a decoding on the CPU where `backend` is another
     * device (StatelessPlaces).
     */
    Recognizer(const std::string & path, ggml_backend_t backend, int threads);
    ~Recognizer();
    Recognizer(const Recognizer &) = delete;
    Recognizer & operator=(const Recognizer &) = delete;

    /**
     * The encoder's output for `samples`, a whole utterance mono at sample_rate(), and the zeros the package's recognize()
     * adds after it, decoder.tail_frames frames of them, [T, joint width] row-major. The encoder also reads
     * decoder.padding_frames frames of silence after those as the padding of a training batch, which T leaves out.
     */
    std::vector<float> encode(const std::vector<float> & samples);

    /** A search of the encoder's output in `context` by `request`. */
    Search search(Context context, const Request & request);

    /**
     * The text of `samples` of any length by `request`: up to audio.chunk_samples as a whole utterance, as the package's
     * recognize() hears it, and longer audio in the chunks of the file's EnergySplitter, each recognized alone, the texts
     * joined without a space, telling `progress` how far it has come.
     */
    Recognition transcribe(const std::vector<float> & samples, const Request & request, const Progress & progress = {});

    /** The words of `keywords` as the vocabulary writes them, each token worth `score`. */
    std::shared_ptr<const Words> words(const std::vector<std::string> & keywords, double score) const;

    /** The text of tokens `ids`, without its fillers unless `fillers` keeps them. */
    std::string text(const std::vector<int32_t> & ids, bool fillers) const;

    /**
     * What `tokens` say of the audio from `first` to `last` seconds, whose first frame is the tokens' first: a token
     * emitted on the silence after the audio is held to its end.
     */
    Recognition recognition(const EmittedTokens & tokens, bool fillers, double first, double last) const;

    /** Where the segments of tokens with the texts `texts` end (::segment_ends()), after one that ends in segment.breaks. */
    std::vector<size_t> segment_ends(const std::vector<std::string> & texts) const;

    /** The seconds of encoder frame `frame`. */
    double seconds(int64_t frame) const { return (double) frame * frame_ms_ / 1000.0; }

    int sample_rate() const { return frontend_.sample_rate(); }
    int tail_frames() const { return tail_; }
    const std::vector<std::string> & tokens() const { return tokens_; }
    const Fillers & fillers() const { return fillers_; }
    const ModelFile & model() const { return model_; }
    const Frontend & frontend() const { return frontend_; }
    const Encoder & encoder() const { return encoder_; }
    StatelessPlaces & places() { return places_; }
    ggml_backend_t backend() const { return backend_; }

private:
    ggml_backend_t backend_;
    ModelFile model_;
    Frontend frontend_;
    Encoder encoder_;
    StatelessPlaces places_;
    EnergySplitter splitter_;
    std::vector<Width> widths_;
    std::vector<std::string> tokens_;
    Fillers fillers_;
    int tail_, padding_, frame_ms_;
    ggml_gallocr_t allocr_;
};

/**
 * A recognition of audio that comes a piece at a time, the package's Stream: the encoder of a stream and a search that
 * goes on from one chunk to the next. The text is the same however the audio is cut.
 */
class Stream {
public:
    /** Told, after each chunk, the samples of the audio whose chunks are computed; answering false stops the stream for good. */
    using Reached = std::function<bool(size_t samples)>;

    /** A stream on `recognizer`, which outlives it and computes one of its calls at a time, by `request`. */
    Stream(Recognizer & recognizer, const Request & request, Reached reached = {});

    /** Takes the next `n` samples and computes the chunks they complete. */
    void push(const float * samples, size_t n);

    /** Ends the audio and computes the rest. No audio at all is refused naming "audio". */
    void end();

    /**
     * The text that no audio to come changes, which only grows: what every hypothesis of the search shows (ShownTokens),
     * whichever goes on.
     */
    const std::string & settled() const { return settled_; }

    /** The recognition of the audio computed so far, by the best hypothesis. */
    Recognition recognition() const;

private:
    bool take(const std::vector<float> & rows);
    /** Moves settled() on to what the hypotheses now share. */
    void settle();

    Recognizer & recognizer_;
    bool fillers_;
    ShownTokens shown_;
    Reached reached_;
    StreamEncoder encoder_;
    Search search_;
    size_t samples_ = 0, chunks_ = 0;
    /** The text of the search's settled tokens, and settled(). */
    std::string decided_, settled_;
};

}  // namespace chibi_asr_v2
