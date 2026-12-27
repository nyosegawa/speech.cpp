// Compares wave stages and both reference compressor groupings with Zyphra's CPU reference.
// Usage: zonos3-small-input-check DUMP [cpu|gpu|DEVICE]
#include <cstdio>
#include <filesystem>
#include <memory>
#include <stdexcept>

#include "args.h"
#include "backend.h"
#include "compare.h"
#include "npy.h"
#include "zonos3-small/input.h"

int main(int argc, char ** argv) {
    try {
        const auto args = utf8_args(argc, argv);
        if (args.size() < 2 || args.size() > 3) {
            std::fprintf(stderr, "usage: zonos3-small-input-check DUMP [cpu|gpu|DEVICE]\n");
            return 2;
        }
        auto dir = std::filesystem::u8path(args[1]);
        const auto path = (dir / "input.gguf").u8string();
        const Layout layout = {"zonos3-small-input", 1, "run reference/zonos3-small/dump.py again", zonos3::input_tensors};
        std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> backend(init_backend(args.size() == 3 ? args[2] : "cpu"), ggml_backend_free);
        const bool cpu = is_cpu_backend(backend.get());
        bool ok = true;
        auto read = [&](const std::string & name) {
            const auto a = read_npy((dir / (name + ".npy")).u8string());
            if (a.f32.empty()) throw std::runtime_error(name + " needs float32 values");
            return a.f32;
        };
        auto check = [&](const std::string & name, const std::vector<float> & got, const std::vector<float> & want, double bound) {
            if (got.size() != want.size()) throw std::runtime_error(name + " has the wrong output length");
            const Diff diff = compare(got, want);
            print_diff(name.c_str(), diff);
            if (!(diff.snr_db >= bound)) ok = false;
        };
        const auto pcm = read("audio");
        auto reference = read("patches");
        std::vector<float> encoded;
        {
            ModelFile m(path, backend.get(), layout, [](const std::string & key) { return key.rfind("wave.", 0) == 0; });
            zonos3::Input input(m, backend.get());
            check("patches", input.patches(pcm), reference, cpu ? 125 : 65);
            for (int i = 0; i < 6; ++i) {
                auto got = input.stage(i, reference);
                auto name = "wave-" + std::to_string(i);
                reference = read(name);
                check(name, got, reference, cpu ? 105 : (i ? 60 : 45));
            }
            encoded = input.encode(pcm);
            check("wave", encoded, reference, cpu ? 100 : 36);
        }
        ModelFile m(path, backend.get(), layout, [](const std::string & key) { return key.rfind("ref.", 0) == 0; });
        zonos3::Input input(m, backend.get());
        for (auto use : {zonos3::Use::Voice, zonos3::Use::Transcription}) {
            const std::string name = use == zonos3::Use::Voice ? "tts" : "asr";
            auto want = read(name);
            check(name, input.compress(use, reference), want, cpu ? 110 : 68);
            check("audio to " + name, input.compress(use, encoded), want, cpu ? 80 : 44);
        }
        return ok ? 0 : 1;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
