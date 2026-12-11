#include <string>
#include <vector>

#include "engine.h"
#include "error.h"
#include "kanaria/recognizer.h"

namespace {

class KanariaEngine : public Engine {
public:
    KanariaEngine(const std::string & path, ggml_backend_t backend) : recognizer_(path, backend) {}

    Recognized transcribe(const std::vector<float> & samples, const RequestValues & values, Run & run) override {
        if (samples.size() < recognizer_.min_samples()) {
            throw Error(Fault::OutOfRange, "the audio has " + std::to_string(samples.size()) + " samples at " + std::to_string(recognizer_.sample_rate()) +
                                               " Hz; the model needs at least " + std::to_string(recognizer_.min_samples()),
                        "audio");
        }
        const kanaria::DecodingKind kind = values.string(SPEECH_OPT_DECODING) == "beam" ? kanaria::DecodingKind::Beam : kanaria::DecodingKind::Greedy;
        const kanaria::Recognition found = recognizer_.transcribe(samples, kind, [&](double done) { return run.progress(done); });
        if (run.stopped()) return {};
        Recognized out;
        out.text = found.text;
        if (values.boolean(SPEECH_OPT_TIMESTAMPS) && !found.ids.empty()) {
            // Each token spans the encoder frame it was emitted on, as NeMo times an RNN-T's tokens.
            const double frame = recognizer_.seconds(1);
            for (size_t i = 0; i < found.ids.size(); i++) out.tokens.push_back({found.starts[i], found.starts[i] + frame, found.token_texts[i]});
            size_t first = 0;
            for (size_t end : recognizer_.segment_ends(found.ids, found.token_texts)) {
                TimedText s{out.tokens[first].start, out.tokens[end - 1].end, ""};
                for (size_t k = first; k < end; k++) s.text += found.token_texts[k];
                out.segments.push_back(s);
                first = end;
            }
        }
        run.progress(1);
        return out;
    }

    void warm_up() override {
        // The first recognition builds Metal's pipelines and compiles Vulkan's shaders, which take seconds.
        recognizer_.recognize(std::vector<float>((size_t) recognizer_.sample_rate(), 0.0f));
    }

private:
    kanaria::Recognizer recognizer_;
};

}  // namespace

/**
 * The table of the options Kanaria v1.0 takes: the language, checked against the model's alone, since the model has no
 * input for it; the decoding, the model card's greedy decoding by default or Parapper's modified beam search; and
 * timestamps, off by default. Audio longer than kanaria.audio.chunk_samples is recognized in chunks
 * (Recognizer::transcribe()).
 */
FamilyInfo describe_kanaria(const std::shared_ptr<const ModelFile> &) {
    FamilyInfo info;
    OptionSpec decoding{SPEECH_OPT_DECODING, false, true, std::string("greedy")};
    decoding.choices = {"greedy", "beam"};
    info.options = {
        {SPEECH_OPT_LANGUAGE, false, false, std::string("auto")},
        {SPEECH_OPT_TIMESTAMPS, false, true, false},
        decoding,
    };
    return info;
}

std::unique_ptr<Engine> load_kanaria(const std::string & path, ggml_backend_t backend, int) {
    return std::make_unique<KanariaEngine>(path, backend);
}
