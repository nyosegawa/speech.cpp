#include "engine.h"
#include "maai-vap/layout.h"
#include "maai-vap/predictor.h"

namespace {

class VapStream final : public TurnStream {
public:
    VapStream(const ModelFile & m, ggml_backend_t backend)
        : predictor_(m, backend), seconds_((double) m.size("maai-vap.frame_samples") / m.size("speech.sample_rate")) {}

    speech_turn_frame predict(const float * a, const float * b) override {
        const auto p = predictor_.predict(predictor_.encode(a, b));
        speech_turn_frame out{};
        out.time_sec = ++frames_ * seconds_;
        for (int s = 0; s < 2; ++s) {
            out.p_now[s] = p.now[s];
            out.p_future[s] = p.future[s];
            out.vad[s] = p.vad[s];
            for (int i = 0; i < 4; ++i) out.p_bins[s][i] = p.bins[s][i];
            out.p_bins_now[s] = 0.5f * (p.bins[s][0] + p.bins[s][1]);
            out.p_bins_future[s] = 0.5f * (p.bins[s][2] + p.bins[s][3]);
        }
        return out;
    }

private:
    maai_vap::Predictor predictor_;
    double seconds_;
    uint64_t frames_ = 0;
};

class VapEngine final : public Engine {
public:
    VapEngine(const std::string & path, ggml_backend_t backend) : file_(path, backend, maai_vap::layout), backend_(backend) {}
    std::unique_ptr<TurnStream> start_turn() override { return std::make_unique<VapStream>(file_, backend_); }
    void warm_up() override {
        const std::vector<float> silence(file_.size("maai-vap.frame_samples"));
        start_turn()->predict(silence.data(), silence.data());
    }

private:
    ModelFile file_;
    ggml_backend_t backend_;
};

}  // namespace

FamilyInfo describe_maai_vap(const std::shared_ptr<const ModelFile> & file) {
    FamilyInfo info;
    info.frame_samples = file->size("maai-vap.frame_samples");
    return info;
}

std::unique_ptr<Engine> load_maai_vap(const std::string & path, ggml_backend_t backend, int) {
    return std::make_unique<VapEngine>(path, backend);
}
