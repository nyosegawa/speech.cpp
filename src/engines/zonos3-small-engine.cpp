#include "engine.h"

#include <algorithm>
#include <cfloat>

#include "backend.h"
#include "error.h"
#include "utf8.h"
#include "wav.h"
#include "zonos3-small/codec.h"
#include "zonos3-small/layout.h"
#include "zonos3-small/recognition.h"
#include "zonos3-small/voice.h"

namespace {

class ZonosStream : public TranscriptionStream {
public:
    ZonosStream(const ModelFile & m, ggml_backend_t backend, const RequestValues & options)
        : stream_(m, backend, options.string(SPEECH_OPT_INSTRUCTIONS), options.string(SPEECH_OPT_PROMPT),
                  options.has(SPEECH_OPT_CHUNK_SIZE_MS) ? (int) options.integer(SPEECH_OPT_CHUNK_SIZE_MS) : 2000) {}

    void push(const float * samples, size_t n) override { stream_.push(samples, n); }
    void end() override { finish({}); }
    void finish(const std::function<bool()> & stopped) {
        stream_.end(stopped);
        result_.text = stream_.text();
        if (stream_.limited()) result_.stop = SPEECH_STOP_MODEL_LIMIT;
    }
    const std::string & text() const override { return stream_.text(); }
    const Recognized & recognized() const override { return result_; }

    Recognized transcribe(const std::vector<float> & samples, Run & run) {
        const auto stopped = [&] { return run.stopped(); };
        stream_.push(samples.data(), samples.size(), stopped);
        if (stopped()) return {};
        finish(stopped);
        if (!stopped()) run.progress(1);
        return result_;
    }

private:
    zonos3::StreamingASR stream_;
    Recognized result_;
};

class ZonosEngine : public Engine {
public:
    ZonosEngine(const std::string & path, const Layout & layout, ggml_backend_t backend, bool synthesis)
        : m_(path, layout, ModelFile::MappedCpu{}), backend_(backend), synthesis_(synthesis) {}

    std::unique_ptr<TranscriptionStream> start_transcription(const RequestValues & values) override {
        return std::make_unique<ZonosStream>(m_, backend_, values);
    }

    Recognized transcribe(const std::vector<float> & samples, const RequestValues & values, Run & run) override {
        if (values.has(SPEECH_OPT_CHUNK_SIZE_MS)) return ZonosStream(m_, backend_, values).transcribe(samples, run);
        const auto result = zonos3::transcribe(m_, backend_, samples, values.string(SPEECH_OPT_INSTRUCTIONS),
                                               values.string(SPEECH_OPT_PROMPT), false, false, [&] { return run.stopped(); });
        if (run.stopped()) return {};
        Recognized out;
        out.text = result.text;
        out.stop = result.limited ? SPEECH_STOP_MODEL_LIMIT : SPEECH_STOP_COMPLETE;
        run.progress(1);
        return out;
    }

    speech_stop speak(const std::string & text, const std::vector<float> &, const RequestValues & values, Run & run) override {
        const zonos3::Sampling settings{(float) values.number(SPEECH_OPT_TEMPERATURE), (int) values.integer(SPEECH_OPT_TOP_K),
                                        (float) values.number(SPEECH_OPT_TOP_P), (float) values.number(SPEECH_OPT_REPETITION_PENALTY)};
        const bool capped = values.has(SPEECH_OPT_MAX_SECONDS);
        const int limit = capped ? (int) std::floor(15 * values.number(SPEECH_OPT_MAX_SECONDS)) : 0;
        if (capped && limit < 1) throw Error(Fault::OutOfRange, "give max_seconds of at least one 15 Hz frame", "max_seconds");
        auto speech = zonos3::speak(m_, backend_, text, values.string(SPEECH_OPT_INSTRUCTIONS), voices_.at(values.string(SPEECH_OPT_VOICE)),
                                     false, limit, settings, values.integer(SPEECH_OPT_SEED),
                                     [&](const float * data, size_t n) { return run.audio(data, n); }, [&] { return run.stopped(); });
        if (speech.cancelled) return SPEECH_STOP_CANCELLED;
        return !speech.limited ? SPEECH_STOP_COMPLETE : capped ? SPEECH_STOP_MAX_SECONDS : SPEECH_STOP_MODEL_LIMIT;
    }

    std::string add_voice(const std::string & name, const std::string & path) override {
        voices_.emplace(name, zonos3::read_voices(m_, backend_, path, starts_with_riff(path)));
        return "";
    }

    void warm_up() override {
        zonos3::Backbone net(m_, backend_, 1);
        net.run({{m_.size("text.system")}}, {}, synthesis_ ? zonos3::Head::Audio : zonos3::Head::Text);
    }

private:
    ModelFile m_;
    ggml_backend_t backend_;
    bool synthesis_;
    std::map<std::string, std::vector<zonos3::Voice>> voices_{{"none", {}}};
};

std::unique_ptr<Engine> load(const std::string & path, ggml_backend_t backend, bool tts) {
    if (!is_cpu_backend(backend))
        throw Error(Fault::Unsupported, "ZONOS3-Small uses memory-mapped CPU weights; select the CPU device", "device");
    return std::make_unique<ZonosEngine>(path, tts ? zonos3::tts_layout : zonos3::asr_layout, backend, tts);
}

}  // namespace

FamilyInfo describe_zonos3_asr(const std::shared_ptr<const ModelFile> &) {
    FamilyInfo info;
    info.options = {
        {SPEECH_OPT_LANGUAGE, false, false, std::string("auto")},
        {SPEECH_OPT_PROMPT, false, true, std::string()},
        {SPEECH_OPT_INSTRUCTIONS, false, true, std::string()},
        {SPEECH_OPT_CHUNK_SIZE_MS, false, true, std::nullopt, 500, 10000},
    };
    return info;
}

FamilyInfo describe_zonos3_tts(const std::shared_ptr<const ModelFile> & m) {
    FamilyInfo info;
    info.voices.push_back({"none", "", "", "speaks without a reference recording"});
    info.voice_codec = m->str("wave.sha256");
    info.voice_recordings = true;
    info.incremental = true;
    info.max_text_tokens = 16384;
    info.count_tokens = [m](const std::string & s) { return zonos3::Text(*m).encode(s).size(); };
    info.options = {
        {SPEECH_OPT_VOICE, true, true},
        {SPEECH_OPT_LANGUAGE, false, false, std::string("auto")},
        {SPEECH_OPT_SEED, false, true, std::nullopt, 0, (double) kMaxSeed},
        {SPEECH_OPT_MAX_SECONDS, false, true, std::nullopt, 0, m->size("zac.max_frames") / 15.0, true},
        {SPEECH_OPT_TOP_K, false, true, (int64_t) m->size("lm.top_k"), 0, 128},
        {SPEECH_OPT_TOP_P, false, true, (double) m->f32("lm.top_p"), 0, 1},
        {SPEECH_OPT_TEMPERATURE, false, true, (double) m->f32("lm.temperature"), 0, FLT_MAX},
        {SPEECH_OPT_REPETITION_PENALTY, false, true, (double) m->f32("lm.penalty"), 0, FLT_MAX, true},
        {SPEECH_OPT_INSTRUCTIONS, false, true, std::string()},
    };
    return info;
}

std::unique_ptr<Engine> load_zonos3_asr(const std::string & path, ggml_backend_t backend, int) { return load(path, backend, false); }
std::unique_ptr<Engine> load_zonos3_tts(const std::string & path, ggml_backend_t backend, int) { return load(path, backend, true); }

void make_zonos3_voice(const std::string & path, const VoiceRecipe & recipe, const std::string & output, ggml_backend_t backend) {
    if (!recipe.embedding.empty() || !recipe.normalize || recipe.lufs)
        throw Error(Fault::Unsupported, "give ZONOS3-Small recordings without embedding or loudness options");
    const ModelFile m(path, backend, zonos3::tts_layout, [](const std::string & key) { return key.rfind("wave.", 0) == 0; });
    std::vector<zonos3::Voice> voices;
    for (const auto & part : recipe.parts) {
        auto added = zonos3::read_voices(m, backend, part.path, !part.voice_file);
        if (part.speaker && (*part.speaker != (int) voices.size() || added.size() != 1))
            throw Error(Fault::InvalidArgument, "give one ZONOS3-Small recording per speaker in order starting at 0", "speaker");
        if (part.transcript) {
            if (part.voice_file) throw Error(Fault::InvalidArgument, "give transcripts with recordings only", "transcript");
            added.front().transcript = *part.transcript;
        }
        for (auto & v : added) voices.push_back(std::move(v));
    }
    zonos3::write_voices(m, voices, output);
}
