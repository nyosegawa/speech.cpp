// Checks the speaker network of a FastConformer model that follows a speaker against Haas-ASR's SpeakerEmbedder on each
// dump of reference/fastconformer/dump_speaker.py: the front end from the audio, then the stem, each stage (its 2D part,
// its time block and its output), the weighted sum, the head, the pooling and the embedding, each from the dump's own
// inputs, so that each stage's error is its own, and the voiceprint of the whole network from the audio, whose cosine
// with the official one is what the speaker condition takes. The dumps are those of the model, in
// <reference out dir>/<its general.name>/speaker/.
//
// usage: fastconformer-speaker-check <model.gguf> <reference out dir> [gpu|cpu|device name]

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

#include "args.h"
#include "backend.h"
#include "compare.h"
#include "error.h"
#include "fastconformer/layout.h"
#include "fastconformer/speaker.h"
#include "npy.h"
#include "weight-types.h"

using namespace fastconformer;

namespace {

/** A dump's [rows, cols] C-order array as ggml [rows, cols] (ne0 = rows), which is its transpose in memory. */
std::vector<float> transposed(const Npy & a) {
    const int64_t rows = a.shape[0], cols = a.shape[1];
    std::vector<float> t((size_t) (rows * cols));
    for (int64_t r = 0; r < rows; r++) {
        for (int64_t c = 0; c < cols; c++) t[(size_t) (c * rows + r)] = a.f32[(size_t) (r * cols + c)];
    }
    return t;
}

double cosine(const std::vector<float> & a, const std::vector<float> & b) {
    double ab = 0, aa = 0, bb = 0;
    for (size_t i = 0; i < a.size() && i < b.size(); i++) {
        ab += (double) a[i] * b[i];
        aa += (double) a[i] * a[i];
        bb += (double) b[i] * b[i];
    }
    return ab / std::sqrt(aa * bb);
}

}  // namespace

int main(int argc, char ** argv) {
    const std::vector<std::string> args = utf8_args(argc, argv);
    if (args.size() < 3) {
        std::fprintf(stderr, "usage: %s <model.gguf> <reference out dir> [gpu|cpu|device name]\n", args[0].c_str());
        return 2;
    }
    try {
        // A file of any type but F32 holds the speaker network's matrices in F16 (layout.cpp).
        if (!takes_weights(args[1], layout, {"F32", "F16", "Q8_0", "Q6_K", "Q5_K", "Q4_K"},
                           "its thresholds are those of the speaker network's matrices in float32 and half precision")) {
            return 2;
        }
        if (ModelFile(args[1], layout).str("fastconformer.speaker.network") == "none") {
            std::fprintf(stderr, "%s has no speaker network\n", args[1].c_str());
            return 2;
        }
        ggml_backend_t backend = init_backend(args.size() > 3 ? args[3] : "");
        std::printf("backend: %s\n", ggml_backend_name(backend));
        bool ok = true;
        {
            // The speaker network's tensors alone: the recognizer's are not needed here.
            const ModelFile model(args[1], backend, layout, [](const std::string & name) { return name.rfind("spk.", 0) == 0; });
            const Speaker speaker(model, backend);
            // Measured on Haas-ja-v1.5's six enrollments of 0.5 to 60 s (Apple M5, 2026-12-18): every stage from its own
            // inputs at 114.7 dB or more on the CPU with F32 matrices, and the voiceprint from the audio at 114.6 dB, a
            // cosine within 1e-9 of 1. Metal rounds the inputs of its matrix kernel to half precision: with F32 or F16
            // matrices the stages give 60.9 dB or more and the voiceprint 60.4 dB, a cosine of 0.9999995. F16 matrices on
            // the CPU, whose dot product rounds the activations to half precision as well and sums in it on ARM, give
            // 50.7 dB at the stages and 49.9 dB at the voiceprint, a cosine of 0.999995. Q8_0 matrices, which no file
            // holds, gave 33.2 dB at the stages and a cosine of 0.99954. A wrong operation shows far below either bound.
            const bool float32 = is_cpu_backend(backend) && model.tensor("spk.head.weight")->type == GGML_TYPE_F32;
            const double stage_db = float32 ? 100 : 45, cosine_min = float32 ? 1 - 1e-8 : 1 - 1e-5;
            std::printf("stage threshold: %.0f dB, voiceprint cosine threshold: %.8f\n", stage_db, cosine_min);
            const std::filesystem::path root = std::filesystem::u8path(args[2]) / std::filesystem::u8path(model.str("general.name")) / "speaker";
            std::vector<std::filesystem::path> cases;
            for (const auto & e : std::filesystem::directory_iterator(root)) {
                if (std::filesystem::exists(e.path() / "voiceprint.npy")) cases.push_back(e.path());
            }
            std::sort(cases.begin(), cases.end());
            if (cases.empty()) throw std::runtime_error("no dump of reference/fastconformer/dump_speaker.py is under " + root.u8string());
            ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
            auto check = [&](const std::string & what, const std::vector<float> & got, const std::vector<float> & want, double bound) {
                const Diff d = compare(got, want);
                print_diff("  " + what, d);
                if (got.size() != want.size() || !(d.snr_db > bound)) {
                    std::printf("  ^ below %.0f dB\n", bound);
                    ok = false;
                }
            };
            for (const auto & d : cases) {
                auto load = [&](const char * name) { return read_npy((d / (std::string(name) + ".npy")).u8string()); };
                const Npy audio = load("audio"), features = load("log_mels");
                const int64_t frames = features.shape[1], used = speaker.kept(frames);
                std::printf("%s (%lld samples, %lld frames, %lld kept)\n", d.filename().u8string().c_str(), (long long) audio.size(),
                            (long long) frames, (long long) used);
                const std::vector<float> want_features = transposed(features);
                ok = ok && speaker.frames(audio.f32.size()) == frames;
                check("features", speaker.features(audio.f32), want_features, stage_db);

                const bool stages = std::filesystem::exists(d / "stem.npy");
                if (stages) {
                    std::vector<Npy> maps = {load("stem")};
                    for (int i = 0; i < speaker.stages(); i++) maps.push_back(load(("stage" + std::to_string(i)).c_str()));
                    {
                        Graph g;
                        ggml_tensor * stem = speaker.stem(g.ctx(), g.input(std::vector<float>(want_features.begin(), want_features.begin() + used * speaker.mels()),
                                                                           speaker.mels(), used));
                        g.output(stem);
                        g.compute(backend, allocr);
                        check("stem", Graph::read(stem), transposed(maps[0]), stage_db);
                    }
                    for (int i = 0; i < speaker.stages(); i++) {
                        Graph g;
                        std::vector<ggml_tensor *> inputs;
                        for (int j = 0; j <= i; j++) inputs.push_back(g.input(transposed(maps[(size_t) j]), maps[(size_t) j].shape[0], maps[(size_t) j].shape[1]));
                        SpeakerStageParts parts;
                        ggml_tensor * out = speaker.stage(g.ctx(), i, inputs, &parts);
                        g.output(parts.conv);
                        g.output(parts.tcm);
                        g.output(out);
                        g.compute(backend, allocr);
                        const std::string s = "stage" + std::to_string(i);
                        check(s + " 2D part", Graph::read(parts.conv), transposed(load((s + "_conv").c_str())), stage_db);
                        check(s + " time block", Graph::read(parts.tcm), transposed(load((s + "_tcm").c_str())), stage_db);
                        check(s, Graph::read(out), transposed(maps[(size_t) i + 1]), stage_db);
                    }
                    const Npy aggregated = load("aggregated"), head = load("head");
                    {
                        Graph g;
                        std::vector<ggml_tensor *> inputs;
                        for (const Npy & map : maps) inputs.push_back(g.input(transposed(map), map.shape[0], map.shape[1]));
                        ggml_tensor * sum = speaker.aggregate(g.ctx(), inputs);
                        ggml_tensor * out = speaker.head(g.ctx(), g.input(transposed(aggregated), aggregated.shape[0], aggregated.shape[1]));
                        g.output(sum);
                        g.output(out);
                        g.compute(backend, allocr);
                        check("aggregated", Graph::read(sum), transposed(aggregated), stage_db);
                        check("head", Graph::read(out), transposed(head), stage_db);
                    }
                    Graph g;
                    ggml_tensor * pooled = speaker.pool(g.ctx(), g.input(transposed(head), head.shape[0], head.shape[1]));
                    g.output(pooled);
                    g.compute(backend, allocr);
                    check("pooled", Graph::read(pooled), load("pooled").f32, stage_db);
                }
                const Npy pooled = load("pooled"), embedding = load("embedding"), voiceprint = load("voiceprint");
                {
                    Graph g;
                    ggml_tensor * out = speaker.embedding(g.ctx(), g.input(pooled.f32, pooled.size()));
                    g.output(out);
                    g.compute(backend, allocr);
                    check("embedding", Graph::read(out), embedding.f32, stage_db);
                }
                const std::vector<float> got = speaker.embed(audio.f32);
                const double c = cosine(got, voiceprint.f32);
                const Diff dv = compare(got, voiceprint.f32);
                std::printf("  %-32s SNR %6.1f dB, max |diff| %.2e, cosine %.9f\n", "voiceprint from the audio", dv.snr_db, dv.max_abs, c);
                if (got.size() != voiceprint.f32.size() || !(c >= cosine_min)) {
                    std::printf("  ^ cosine below %.8f\n", cosine_min);
                    ok = false;
                }
            }
            ggml_gallocr_free(allocr);
            // Audio outside the official limits is refused.
            for (size_t n : {speaker.min_samples() - 1, speaker.max_samples() + 1}) {
                try {
                    speaker.embed(std::vector<float>(n, 0.0f));
                    std::printf("an enrollment of %zu samples was taken\n", n);
                    ok = false;
                } catch (const Error & e) {
                    std::printf("%zu samples refused: %s\n", n, e.what());
                    ok = ok && e.fault() == Fault::InvalidArgument && e.input() == "audio";
                }
            }
        }
        ggml_backend_free(backend);
        return ok ? 0 : 1;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
