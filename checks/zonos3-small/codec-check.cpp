// Compares ZAC dequantization, transformer stages, ConvNeXt and waveform synthesis with the official CPU decoder.
// Usage: zonos3-small-codec-check DUMP [cpu|gpu|DEVICE]
#include <cstdio>
#include <filesystem>
#include <memory>
#include <stdexcept>

#include "args.h"
#include "backend.h"
#include "compare.h"
#include "npy.h"
#include "zonos3-small/codec.h"

int main(int argc, char ** argv) {
    try {
        const auto args = utf8_args(argc, argv);
        if (args.size() < 2 || args.size() > 3) {
            std::fprintf(stderr, "usage: zonos3-small-codec-check DUMP [cpu|gpu|DEVICE]\n");
            return 2;
        }
        const auto dir = std::filesystem::u8path(args[1]);
        const auto path = (dir / "codec.gguf").u8string();
        const Layout layout = {"zonos3-small-codec", 1, "run reference/zonos3-small/codec.py again", zonos3::codec_tensors};
        std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> backend(init_backend(args.size() == 3 ? args[2] : "cpu"), ggml_backend_free);
        const bool cpu = is_cpu_backend(backend.get());
        auto load = [&](const std::string & name) { return read_npy((dir / (name + ".npy")).u8string()); };
        bool ok = true;
        auto check = [&](const std::string & name, const std::vector<float> & got, const std::vector<float> & want, double bound) {
            if (got.empty() || got.size() != want.size()) throw std::runtime_error("invalid shape for " + name);
            const Diff d = compare(got, want);
            print_diff(name, d);
            if (!(d.snr_db >= bound)) ok = false;
        };
        const auto codes = load("codes").i32;
        std::vector<float> ref = load("latent").f32, full;
        {
            ModelFile m(path, backend.get(), layout, [](const std::string & key) {
                return key.rfind("zac.vq.", 0) == 0 || key.rfind("zac.sem.", 0) == 0;
            });
            full = zonos3::Codec(m, backend.get()).latents(codes);
            check("latents", full, ref, cpu ? 90 : 45);
        }
        for (int i = 0; i < 5; ++i) {
            ModelFile m(path, backend.get(), layout, [&](const std::string & key) {
                return key.rfind("zac.stage." + std::to_string(i) + ".", 0) == 0;
            });
            zonos3::Codec codec(m, backend.get());
            auto name = "stage-" + std::to_string(i);
            auto got = codec.stage(i, ref);
            ref = load(name).f32;
            check(name, got, ref, cpu ? 80 : 42);
            full = codec.stage(i, full);
            print_diff("codes to " + name, compare(full, ref));
        }
        ModelFile m(path, backend.get(), layout, [](const std::string & key) {
            return key.rfind("zac.head.", 0) == 0 || key == "zac.to_external_kernel";
        });
        zonos3::Codec codec(m, backend.get());
        const auto head = load("head").f32, pcm = load("pcm").f32;
        check("head", codec.head(ref), head, cpu ? 90 : 45);
        check("waveform", codec.synthesize(head), pcm, cpu ? 85 : 42);
        check("codes to waveform", codec.synthesize(codec.head(full)), pcm, cpu ? 70 : 30);
        if (cpu) {
            const ModelFile mapped(path, layout, ModelFile::MappedCpu{});
            std::vector<float> streamed;
            zonos3::AudioStream stream(mapped, backend.get(), [&](const float * data, size_t n) {
                streamed.insert(streamed.end(), data, data + n);
                return true;
            });
            for (size_t i = 0; i < codes.size(); i += 10) {
                zonos3::Codes frame;
                std::copy_n(codes.data() + i, 10, frame.begin());
                stream.push(frame);
            }
            stream.end();
            check("streamed waveform", streamed, pcm, 70);
        }
        return ok ? 0 : 1;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
