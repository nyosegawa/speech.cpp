#include <string>
#include <vector>

#include "engine.h"
#include "error.h"
#include "kanaria/recognizer.h"

namespace {

class KanariaEngine : public Engine {
public:
    KanariaEngine(const std::string & path, ggml_backend_t backend) : recognizer_(path, backend) {}

    /** The encoder reports half the progress, and the decoding the other half by the frames it has passed. */
    Recognized transcribe(const std::vector<float> & samples, const RequestValues & values, Run & run) override {
        check_length(samples.size());
        const kanaria::DecodingKind kind = values.string(SPEECH_OPT_DECODING) == "beam" ? kanaria::DecodingKind::Beam : kanaria::DecodingKind::Greedy;
        const std::vector<float> encoded = recognizer_.encode(samples);
        if (!run.progress(0.5)) return {};
        const kanaria::Decoding found = recognizer_.decode(encoded, kind, [&](double done) { return run.progress(0.5 + done / 2); });
        if (run.stopped()) return {};
        Recognized out;
        out.text = recognizer_.text(found.ids);
        if (values.boolean(SPEECH_OPT_TIMESTAMPS)) {
            // Each token spans the encoder frame it was emitted on, as NeMo times an RNN-T's tokens.
            const std::vector<std::string> texts = recognizer_.token_texts(found.ids);
            for (size_t i = 0; i < texts.size(); i++) {
                out.tokens.push_back({recognizer_.seconds(found.frames[i]), recognizer_.seconds(found.frames[i] + 1), texts[i]});
            }
            size_t first = 0;
            for (size_t end : recognizer_.segment_ends(found.ids)) {
                TimedText s{out.tokens[first].start, out.tokens[end - 1].end, ""};
                for (size_t k = first; k < end; k++) s.text += texts[k];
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
    void check_length(size_t samples) const {
        const double rate = recognizer_.sample_rate();
        if (samples < recognizer_.min_samples()) {
            throw Error(Fault::OutOfRange, "the audio has " + std::to_string(samples) + " samples at " + std::to_string((int) rate) +
                                               " Hz; the model needs at least " + std::to_string(recognizer_.min_samples()),
                        "audio");
        }
        if (samples > recognizer_.max_samples()) {
            throw Error(Fault::OutOfRange, "the audio is " + std::to_string(samples / rate) + " s long; the model takes at most " +
                                               std::to_string(recognizer_.max_samples() / rate) +
                                               " s, so recognize a longer recording by its regions of speech (speech asr --vad)",
                        "audio");
        }
    }

    kanaria::Recognizer recognizer_;
};

}  // namespace

/**
 * The table of the options Kanaria v1.0 takes: the language, checked against the model's alone, since the model has no
 * input for it; the decoding, the model card's greedy decoding by default or Parapper's modified beam search; and
 * timestamps, off by default.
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
