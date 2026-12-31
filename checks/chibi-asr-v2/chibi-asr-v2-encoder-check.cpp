// Checks chibi-asr-v2's encoder against the package on each dump of reference/chibi-asr-v2/dump.py, from the dump's
// features, in the order data flows: the convolutions before the stacks, the stream after each stack and the encoder's
// output, of a whole utterance, which the encoder hears with the padding of the model file after it, and then of each chunk
// of a stream, whose worst it prints. The dumps are those of the model, in <reference out dir>/<its general.name>/.
//
// usage: chibi-asr-v2-encoder-check <model.gguf> <reference out dir> [gpu|cpu|device name]

#include <chrono>
#include <cstdio>
#include <string>
#include <vector>

#include "args.h"
#include "backend.h"
#include "chibi-asr-v2/encoder.h"
#include "chibi-asr-v2/frontend.h"
#include "chibi-asr-v2/layout.h"
#include "compare.h"
#include "npy.h"
#include "reference-dumps.h"
#include "weight-types.h"

using namespace chibi_asr_v2;

namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}

/** The stages by the names of their dumps, after "full_" or "stream_". */
std::vector<std::pair<std::string, ggml_tensor *>> named(const EncoderStages & stages) {
    std::vector<std::pair<std::string, ggml_tensor *>> out = {{"embed", stages.embed}};
    for (size_t s = 0; s < stages.stacks.size(); s++) out.push_back({"stack" + std::to_string(s), stages.stacks[s]});
    out.push_back({"encoded", stages.out});
    return out;
}

}  // namespace

int main(int argc, char ** argv) {
    const std::vector<std::string> args = utf8_args(argc, argv);
    if (args.size() < 3) {
        std::fprintf(stderr, "usage: %s <model.gguf> <reference out dir> [gpu|cpu|device name]\n", args[0].c_str());
        return 2;
    }
    try {
        if (!takes_weights(args[1], layout, {"F32", "F16"}, "its bounds are those of float32 and half precision")) return 2;
        ggml_backend_t backend = init_backend(args.size() > 3 ? args[3] : "");
        std::printf("backend: %s\n", ggml_backend_name(backend));
        bool ok = true;
        {
            const ModelFile model(args[1], backend, layout);
            const Encoder encoder(model);
            const Frontend frontend(model);
            const int64_t padding = model.u32("chibi-asr-v2.decoder.padding_frames");
            // Measured on an Apple M5 on 2026-12-31, the least of every stage of 8 dumps: 104.7 dB on the CPU with F32
            // weights and 42.3 dB with F16, and 49.5 and 48.6 dB on Metal, whose matrix kernel rounds its inputs to half
            // precision. A wrong layer falls far below.
            const double least = is_cpu_backend(backend) && model.tensor("enc.proj.weight")->type == GGML_TYPE_F32 ? 90 : 35;
            ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
            ggml_gallocr_t stream_allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
            for (const auto & d : reference_dumps(args[2], model)) {
                const auto dump = [&](const std::string & name) { return read_npy((d / (name + ".npy")).u8string()); };
                Npy features = dump("features");
                std::printf("%s (%lld feature frames)\n", d.filename().u8string().c_str(), (long long) features.shape[0]);
                {
                    frontend.append_silence(features.f32, padding);
                    Graph g;
                    EncoderStages stages;
                    ggml_tensor * out = encoder.whole(g, features.f32, features.shape[0] + padding, padding, &stages);
                    for (const auto & [name, tensor] : named(stages)) g.output(tensor);
                    g.output(out);
                    const auto t0 = Clock::now();
                    g.compute(backend, allocr);
                    std::printf("  a whole utterance, %.1f ms\n", ms_since(t0));
                    for (const auto & [name, tensor] : named(stages)) {
                        const std::vector<float> got = Graph::read(tensor);
                        const Npy want = dump("full_" + name);
                        const Diff diff = compare(got, want.f32);
                        print_diff("    " + name, diff);
                        ok = ok && got.size() == want.f32.size() && diff.snr_db > least;
                    }
                }
                const Npy heard = dump("stream_features");
                const size_t mels = (size_t) heard.shape[1], step = (size_t) encoder.chunk_step() * mels, read = (size_t) encoder.chunk_features() * mels;
                const EncoderCache cache(encoder, backend);
                Graph g;
                EncoderStages stages;
                const Encoder::Chunk chunk = encoder.chunk(g, cache, &stages);
                for (const auto & [name, tensor] : named(stages)) g.output(tensor);
                g.output(chunk.out);
                std::vector<std::vector<float>> got(named(stages).size());
                double ms = 0;
                int64_t chunks = 0;
                for (size_t at = 0; at + read <= heard.f32.size(); at += step, chunks++) {
                    encoder.set(g, chunk, std::vector<float>(heard.f32.begin() + (ptrdiff_t) at, heard.f32.begin() + (ptrdiff_t) (at + read)), chunks);
                    const auto t0 = Clock::now();
                    if (chunks == 0) g.compute(backend, stream_allocr);
                    else g.compute_again(backend);
                    ms += ms_since(t0);
                    size_t i = 0;
                    for (const auto & [name, tensor] : named(stages)) {
                        const std::vector<float> values = Graph::read(tensor);
                        got[i].insert(got[i].end(), values.begin(), values.end());
                        i++;
                    }
                }
                std::printf("  a stream of %lld chunks, %.2f ms each\n", (long long) chunks, ms / (double) chunks);
                size_t i = 0;
                for (const auto & [name, tensor] : named(stages)) {
                    const Npy want = dump("stream_" + name);
                    const size_t size = (size_t) ggml_nelements(tensor);
                    bool whole = got[i].size() == want.f32.size();
                    Diff worst;
                    for (size_t c = 0; whole && c < (size_t) chunks; c++) keep_worst(worst, compare(&got[i][c * size], &want.f32[c * size], size));
                    print_diff("    " + name, worst);
                    ok = ok && whole && worst.snr_db > least;
                    i++;
                }
            }
            ggml_gallocr_free(allocr);
            ggml_gallocr_free(stream_allocr);
        }
        ggml_backend_free(backend);
        return ok ? 0 : 1;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
