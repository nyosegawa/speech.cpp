// Compares one complete CPU transcript with the reference text for the same waveform.
// Usage: zonos3-small-asr-check MODEL.gguf AUDIO.npy TRANSCRIPT [INSTRUCTIONS]
#include <cstdio>
#include <memory>

#include "args.h"
#include "backend.h"
#include "npy.h"
#include "zonos3-small/recognition.h"
#include "zonos3-small/layout.h"

int main(int argc, char ** argv) {
    try {
        const auto args = utf8_args(argc, argv);
        if (args.size() < 4 || args.size() > 5) {
            std::fprintf(stderr, "usage: zonos3-small-asr-check MODEL.gguf AUDIO.npy TRANSCRIPT [INSTRUCTIONS]\n");
            return 2;
        }
        std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> backend(start_device(find_device("cpu"), 4), ggml_backend_free);
        const ModelFile model(args[1], zonos3::asr_layout, ModelFile::MappedCpu{});
        const auto pcm = read_npy(args[2]);
        if (pcm.shape.size() != 1 || pcm.f32.empty()) throw std::runtime_error("expected mono float32 PCM at 44100 Hz");
        zonos3::Backbone net(model, backend.get(), nullptr, zonos3::Head::Text);
        const auto result = zonos3::transcribe(model, net, pcm.f32, args.size() == 5 ? args[4] : "", "", false, false);
        std::printf("%zu tokens, %s\n%s\n", result.tokens.size(), result.limited ? "length limit" : "end of text", result.text.c_str());
        return result.limited || result.text != args[3] ? 1 : 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
