#include <algorithm>
#include <cmath>
#include <memory>
#include <string>
#include <vector>

#include "chibi-asr-v2/recognizer.h"
#include "engine.h"
#include "error.h"
#include "keywords.h"

namespace {

using chibi_asr_v2::Context;
using chibi_asr_v2::Recognition;
using chibi_asr_v2::Request;

/** The milliseconds of a chunk of a stream, whose frames before the encoder's downsampling are half its output's. */
int64_t chunk_ms(const ModelFile & m) {
    return (int64_t) m.u32("chibi-asr-v2.streaming.chunk_frames") / 2 * m.u32("chibi-asr-v2.decoder.frame_ms");
}

class ChibiAsrV2Engine : public Engine {
public:
    ChibiAsrV2Engine(const std::string & path, ggml_backend_t backend, int threads)
        : recognizer_(path, backend, threads), widths_(chibi_asr_v2::widths(recognizer_.model())) {}

    Recognized transcribe(const std::vector<float> & samples, const RequestValues & values, Run & run) override {
        if (samples.empty()) throw Error(Fault::OutOfRange, "the audio has no samples; the model needs at least one", "audio");
        const Request request = request_of(values);
        Recognition found;
        if (values.has(SPEECH_OPT_CHUNK_SIZE_MS)) {
            chibi_asr_v2::Stream stream(recognizer_, request, [&](size_t reached) { return run.progress((double) reached / (double) samples.size()); });
            stream.push(samples.data(), samples.size());
            stream.end();
            found = stream.recognition();
        } else {
            found = recognizer_.transcribe(samples, request, [&](double done) { return run.progress(done); });
        }
        if (run.stopped()) return {};
        Recognized out = recognized(found, samples.size(), values.boolean(SPEECH_OPT_TIMESTAMPS));
        run.progress(1);
        return out;
    }

    std::unique_ptr<TranscriptionStream> start_transcription(const RequestValues & values) override {
        return std::make_unique<Transcription>(*this, request_of(values), values.boolean(SPEECH_OPT_TIMESTAMPS));
    }

    void warm_up() override {
        // The first recognition builds Metal's pipelines and compiles Vulkan's shaders, which take seconds, for the
        // encoder of whole audio, that of a stream and a search on the device, which a request can ask for. A search on
        // the CPU makes its copy of the decoding's tensors.
        const std::vector<float> second((size_t) recognizer_.sample_rate(), 0.0f);
        const std::vector<float> encoded = recognizer_.encode(second);
        Request request;
        request.beam = widths_.back().beam;
        for (DecodeOn on : {DecodeOn::Device, DecodeOn::Cpu}) {
            request.on = on;
            recognizer_.search(Context::Whole, request).advance(encoded);
        }
        chibi_asr_v2::Stream stream(recognizer_, request);
        stream.push(second.data(), second.size());
        stream.end();
    }

    bool computes_on_cpu() const override { return true; }

private:
    /** A stream whose settled text is the part of its text that every hypothesis of the search shares. */
    class Transcription : public TranscriptionStream {
    public:
        Transcription(ChibiAsrV2Engine & engine, const Request & request, bool timestamps)
            : engine_(engine), stream_(engine.recognizer_, request), timestamps_(timestamps) {}

        void push(const float * samples, size_t n) override {
            samples_ += n;
            stream_.push(samples, n);
        }

        void end() override {
            stream_.end();
            recognized_ = engine_.recognized(stream_.recognition(), samples_, timestamps_);
            ended_ = true;
        }

        const std::string & text() const override { return ended_ ? recognized_.text : stream_.settled(); }
        const Recognized & recognized() const override { return recognized_; }

    private:
        ChibiAsrV2Engine & engine_;
        chibi_asr_v2::Stream stream_;
        bool timestamps_, ended_ = false;
        size_t samples_ = 0;
        Recognized recognized_;
    };

    /** The recognition the request asks for, after checking what its options ask of each other. */
    Request request_of(const RequestValues & values) const {
        Request request;
        request.fillers = values.string(SPEECH_OPT_TRANSCRIPT_MODE) == "verbatim";
        request.on = values.boolean(SPEECH_OPT_DECODE_ON_CPU) ? DecodeOn::Cpu : DecodeOn::Device;
        const chibi_asr_v2::Width width = width_of(values);
        request.beam = width.beam;
        const std::vector<std::string> keywords = keywords_of(values, {SPEECH_OPT_KEYWORDS_ALPHA});
        if (keywords.empty()) return request;
        if (!values.has(SPEECH_OPT_KEYWORDS_ALPHA) && width.word_score == 0) {
            throw Error(Fault::InvalidArgument,
                        "the model's file has no score of keywords for greedy decoding; give keywords_alpha, or search with decoding beam",
                        speech_option_name(SPEECH_OPT_KEYWORDS_ALPHA));
        }
        const double score = values.has(SPEECH_OPT_KEYWORDS_ALPHA) ? values.number(SPEECH_OPT_KEYWORDS_ALPHA) : width.word_score;
        request.words = naming(speech_option_name(SPEECH_OPT_KEYWORDS), [&] { return recognizer_.words(keywords, score); });
        return request;
    }

    /** The width the request searches with: 1 for greedy decoding, which takes no beam_size, or else one of the file's. */
    const chibi_asr_v2::Width & width_of(const RequestValues & values) const {
        const char * option = speech_option_name(SPEECH_OPT_BEAM_SIZE);
        if (values.string(SPEECH_OPT_DECODING) == "greedy") {
            if (!values.given(SPEECH_OPT_BEAM_SIZE)) return widths_.front();
            throw Error(Fault::InvalidArgument, "the option beam_size applies only to beam search; leave it out or give decoding beam", option);
        }
        const int64_t beam = values.integer(SPEECH_OPT_BEAM_SIZE);
        std::string sizes;
        for (auto width = widths_.begin() + 1; width != widths_.end(); ++width) {
            if (width->beam == beam) return *width;
            sizes += (sizes.empty() ? "" : ", ") + std::to_string(width->beam);
        }
        throw Error(Fault::OutOfRange, "the model has settings for beams of " + sizes + " hypotheses, not " + std::to_string(beam) + "; give one of them",
                    option);
    }

    /** What a request finds in a recognition of `samples` samples: the text, and with `timestamps` its tokens and segments. */
    Recognized recognized(const Recognition & found, size_t samples, bool timestamps) const {
        Recognized out;
        out.text = found.text;
        if (!timestamps) return out;
        // Each token spans the encoder frame it was emitted on, as NeMo times an RNN-T's tokens, within the audio.
        const double frame = recognizer_.seconds(1), seconds = (double) samples / recognizer_.sample_rate();
        for (size_t i = 0; i < found.token_texts.size(); i++) {
            out.tokens.push_back({found.starts[i], std::min(found.starts[i] + frame, seconds), found.token_texts[i]});
        }
        size_t first = 0;
        for (size_t end : recognizer_.segment_ends(found.token_texts)) {
            TimedText s{out.tokens[first].start, out.tokens[end - 1].end, ""};
            for (size_t k = first; k < end; k++) s.text += found.token_texts[k];
            out.segments.push_back(s);
            first = end;
        }
        return out;
    }

    chibi_asr_v2::Recognizer recognizer_;
    std::vector<chibi_asr_v2::Width> widths_;
};

}  // namespace

/**
 * The table of the options chibi-asr-v2 takes: the language, checked against the model's alone, since the model has no
 * input for it; timestamps, off by default; the decoding, the package's beam search by default or its greedy search, and
 * the beam's width, one the file has a blank penalty for; the keywords, which steer the decoding's own tokens, so that
 * timestamps go with them, and the score of each of their tokens, whose default is the width's; chunk_size_ms, without a
 * default, which streams a request where it is set; and the transcript mode, which keeps or drops the fillers the model
 * writes as tokens of their own. The decoding computes on the CPU by default whatever the weights' type: a step's
 * matrices are 256 wide, which the CPU multiplies in less time than a round trip to a GPU takes. On an Apple M5 with
 * Metal, the search of 43.8 s of audio in F32 took 70 ms greedily on the CPU and 127 ms on Metal, and 180 and 460 ms with
 * a beam of 8 (medians of 5 runs, 2026-12-31).
 */
FamilyInfo describe_chibi_asr_v2(const std::shared_ptr<const ModelFile> & file) {
    FamilyInfo info;
    const std::vector<chibi_asr_v2::Width> widths = chibi_asr_v2::widths(*file);
    const int64_t chunk = chunk_ms(*file);
    OptionSpec decoding{SPEECH_OPT_DECODING, false, true, std::string("beam")};
    decoding.choices = {"beam", "greedy"};
    const bool fillers = file->boolean("chibi-asr-v2.decoder.write_fillers");
    OptionSpec mode{SPEECH_OPT_TRANSCRIPT_MODE, false, true, std::string(fillers ? "verbatim" : "clean")};
    mode.choices = {"verbatim", "clean"};
    info.options = {
        {SPEECH_OPT_LANGUAGE, false, false, std::string("auto")},
        {SPEECH_OPT_TIMESTAMPS, false, true, false},
        decoding,
        {SPEECH_OPT_DECODE_ON_CPU, false, true, true},
        {SPEECH_OPT_KEYWORDS, false, true, std::string()},
        // The score where a request gives none is that of its beam, so the option has no default of its own.
        {SPEECH_OPT_KEYWORDS_ALPHA, false, true, std::nullopt, 0, INFINITY, true},
        {SPEECH_OPT_CHUNK_SIZE_MS, false, true, std::nullopt, (double) chunk, (double) chunk},
        mode,
        {SPEECH_OPT_BEAM_SIZE, false, true, (int64_t) file->u32("chibi-asr-v2.decoder.default_beam_size"), (double) widths[1].beam,
         (double) widths.back().beam},
    };
    return info;
}

std::unique_ptr<Engine> load_chibi_asr_v2(const std::string & path, ggml_backend_t backend, int threads) {
    return std::make_unique<ChibiAsrV2Engine>(path, backend, threads);
}
