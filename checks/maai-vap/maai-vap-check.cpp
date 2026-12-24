// Compares the streamed encoders and the prediction network with official MaAI features and distributions.
// Usage: maai-vap-check MODEL.gguf REFERENCE_OUT [cpu|gpu|DEVICE]
#include <cstdio>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "args.h"
#include "backend.h"
#include "compare.h"
#include "maai-vap/layout.h"
#include "maai-vap/predictor.h"
#include "nemotron.h"
#include "npy.h"

namespace {

void append(std::vector<float> & out, const maai_vap::Prediction & p) {
    for (auto * pair : {p.now, p.future, p.vad}) out.insert(out.end(), pair, pair + 2);
    for (const auto & bins : p.bins) out.insert(out.end(), bins, bins + 4);
    for (int i : {0, 2}) for (const auto & bins : p.bins) out.push_back((bins[i] + bins[i + 1]) * 0.5f);
}

bool check(const ModelFile & m, ggml_backend_t backend, const std::string & folder) {
    const auto dir = std::filesystem::u8path(folder) / std::filesystem::u8path(m.str("general.name"));
    const auto audio = read_npy((dir / "audio.npy").u8string());
    if (audio.shape.size() != 2 || audio.shape[0] != 2 || audio.f32.empty()) throw std::runtime_error("expected float32 audio [2, samples]");
    const int step = m.size("maai-vap.frame_samples"), d = m.size("maai-vap.dim");
    const int64_t n = audio.shape[1], frames = n / step;
    auto read = [&](const char * file, std::vector<int64_t> shape) {
        auto a = read_npy((dir / file).u8string());
        if (a.shape != shape || a.f32.empty()) throw std::runtime_error(std::string(file) + " has the wrong shape or type");
        return a.f32;
    };
    const auto features = read("features.npy", {frames, 2, d});
    const auto logits = read("logits.npy", {frames, 256});
    const auto outputs = read("outputs.npy", {frames, 18});
    bool ok = true;
    if (m.str("maai-vap.size") == "medium+") ok = verify_nemotron(m, backend, dir.u8string());
    std::vector<float> encoded, projected, predictions, end_to_end;
    maai_vap::Predictor stream(m, backend);
    std::vector<float> prefix;
    if (m.str("maai-vap.size") == "large") prefix = read("prefix.npy", {m.u32("maai-vap.voxtral.n_left"), 2, d});
    maai_vap::Predictor trunk(m, backend, prefix);
    for (int64_t i = 0; i < frames; ++i) {
        const float * a = audio.f32.data() + i * step;
        auto x = stream.encode(a, a + n);
        encoded.insert(encoded.end(), x.begin(), x.end());
        append(end_to_end, stream.predict(x));
        auto first = features.begin() + i * 2 * d;
        std::vector<float> z;
        append(predictions, trunk.predict(std::vector<float>(first, first + 2 * d), &z));
        projected.insert(projected.end(), z.begin(), z.end());
    }
    auto compare_stage = [&](const char * name, const std::vector<float> & got, const std::vector<float> & want, double db) {
        const Diff diff = compare(got, want);
        print_diff(name, diff);
        if (got.size() != want.size() || !(diff.snr_db >= db)) ok = false;
    };
    bool cpu = is_cpu_backend(backend);
    compare_stage("encoder projections", encoded, features, cpu ? 80 : 48);
    compare_stage("VAP logits", projected, logits, cpu ? 90 : 50);
    compare_stage("VAP probabilities", predictions, outputs, cpu ? 90 : 50);
    compare_stage("stream from audio", end_to_end, outputs, cpu ? 75 : 45);
    return ok;
}

}  // namespace

int main(int argc, char ** argv) {
    try {
        const auto args = utf8_args(argc, argv);
        if (args.size() < 3 || args.size() > 4) {
            std::fprintf(stderr, "usage: maai-vap-check MODEL.gguf REFERENCE_OUT [cpu|gpu|DEVICE]\n");
            return 2;
        }
        std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> backend(init_backend(args.size() == 4 ? args[3] : ""), ggml_backend_free);
        ModelFile m(args[1], backend.get(), maai_vap::layout);
        return check(m, backend.get(), args[2]) ? 0 : 1;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
