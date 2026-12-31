// Checks chibi-asr-v2's log-mel against each dump of reference/chibi-asr-v2/dump.py: that of a whole utterance and the
// zeros after it, and that of a stream, whose audio is followed by the features of silence. The dumps are those of the
// model, in <reference out dir>/<its general.name>/.
//
// usage: chibi-asr-v2-frontend-check <model.gguf> <reference out dir>

#include <cstdio>

#include "args.h"
#include "backend.h"
#include "chibi-asr-v2/frontend.h"
#include "chibi-asr-v2/layout.h"
#include "compare.h"
#include "npy.h"
#include "reference-dumps.h"

using namespace chibi_asr_v2;

int main(int argc, char ** argv) {
    const std::vector<std::string> args = utf8_args(argc, argv);
    if (args.size() < 3) {
        std::fprintf(stderr, "usage: %s <model.gguf> <reference out dir>\n", args[0].c_str());
        return 2;
    }
    try {
        start_ggml();
        // The frontend runs on the host; the backend only holds its tensors.
        ggml_backend_t backend = init_backend("cpu");
        bool ok = true;
        {
            const ModelFile model(args[1], backend, layout);
            const Frontend frontend(model);
            const size_t tail = model.u32("chibi-asr-v2.decoder.tail_frames") * (size_t) frontend.hop();
            for (const auto & d : reference_dumps(args[2], model)) {
                const Npy audio = read_npy((d / "audio.npy").u8string());
                const Npy whole = read_npy((d / "features.npy").u8string()), stream = read_npy((d / "stream_features.npy").u8string());
                std::printf("%s (%lld and %lld frames)\n", d.filename().u8string().c_str(), (long long) whole.shape[0], (long long) stream.shape[0]);
                std::vector<float> heard = audio.f32;
                heard.resize(heard.size() + tail, 0.0f);
                std::vector<float> followed = frontend.features(audio.f32);
                while (followed.size() < stream.f32.size()) followed.insert(followed.end(), frontend.silence().begin(), frontend.silence().end());
                for (const auto & [what, got, want] : {std::make_tuple("  a whole utterance's", frontend.features(heard), &whole),
                                                       std::make_tuple("  a stream's", followed, &stream)}) {
                    const Diff diff = compare(got, want->f32);
                    print_diff(what, diff);
                    // Measured on an Apple M5 on 2026-12-31: 113 to 125 dB, the gap between torch's float32 transform and
                    // this double precision one. A wrong window, edge, filter or normalization falls far below.
                    ok = ok && got.size() == want->f32.size() && diff.snr_db > 90;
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
