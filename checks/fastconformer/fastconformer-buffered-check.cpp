// Checks the buffered stream of a FastConformer trained to stream as well (Haas-ja-v1.5) against Haas-ASR's
// transcribe_streaming() on each dump of reference/fastconformer/dump.py --stream, in the order data flows: the steps
// the stream takes over the dump's audio, exactly; for the two steps the dump keeps, the features of the step's buffer
// from the audio, then the encoder with the window placed on the buffer from the dump's own features; then the whole
// stream from the dump's audio, its tokens and the frames they were emitted on exactly, and its text, decoded on the
// CPU's copy of the tensors and, on a GPU, on the GPU, each step's frames as the step gives them. The dumps are those
// under <reference out dir>/<its general.name>/ that hold steps.npy, each decoded in the transcript mode its meta.json
// names and following the speaker of its voiceprint.npy in focus mode where it has one.
//
// usage: fastconformer-buffered-check <model.gguf> <reference out dir> [gpu|cpu|device name]

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <stdexcept>

#include "args.h"
#include "backend.h"
#include "compare.h"
#include "dump-mode.h"
#include "fastconformer/buffered.h"
#include "fastconformer/layout.h"
#include "fastconformer/recognizer.h"
#include "fastconformer/stream.h"
#include "json-reader.h"
#include "npy.h"
#include "reference-dumps.h"
#include "weight-types.h"

using namespace fastconformer;

namespace {

/** The folders under <root>/<general.name>/ that hold steps.npy, sorted. */
std::vector<std::filesystem::path> stream_dumps(const std::string & root, const ModelFile & model) {
    const std::filesystem::path dir = std::filesystem::u8path(root) / std::filesystem::u8path(model.str("general.name"));
    std::vector<std::filesystem::path> dumps;
    if (std::filesystem::is_directory(dir)) {
        for (const auto & e : std::filesystem::recursive_directory_iterator(dir, std::filesystem::directory_options::follow_directory_symlink)) {
            if (e.is_regular_file() && e.path().filename() == "steps.npy") dumps.push_back(e.path().parent_path());
        }
    }
    std::sort(dumps.begin(), dumps.end());
    if (dumps.empty()) throw std::runtime_error("no dump of reference/fastconformer/dump.py --stream is under " + dir.u8string());
    return dumps;
}

/** The window a dump's meta.json gives, in encoder frames. */
Window dump_window(const std::filesystem::path & dump) {
    const JsonValue meta = parse_json(dump_text(dump / "meta.json"));
    const JsonValue * w = meta.member("window");
    if (!w || !w->member("left") || !w->member("chunk") || !w->member("right")) throw std::runtime_error(dump.u8string() + "/meta.json has no window");
    return {std::stoi(w->member("left")->text), std::stoi(w->member("chunk")->text), std::stoi(w->member("right")->text)};
}

std::string frames_text(const std::vector<int64_t> & frames) {
    std::string s;
    for (int64_t f : frames) s += " " + std::to_string(f);
    return s;
}

}  // namespace

int main(int argc, char ** argv) {
    const std::vector<std::string> args = utf8_args(argc, argv);
    if (args.size() < 3) {
        std::fprintf(stderr, "usage: %s <model.gguf> <reference out dir> [gpu|cpu|device name]\n", args[0].c_str());
        return 2;
    }
    try {
        if (!takes_weights(args[1], layout, {"F32", "F16"}, "its bounds are those of float32 and half precision, and it wants Haas-ASR's tokens")) {
            return 2;
        }
        ggml_backend_t backend = init_backend(args.size() > 3 ? args[3] : "");
        std::printf("backend: %s\n", ggml_backend_name(backend));
        bool ok = true;
        {
            Recognizer recognizer(args[1], backend, default_threads());
            if (!recognizer.buffered()) throw std::runtime_error(args[1] + " was not trained to stream; give Haas-ja-v1.5");
            const ModelFile & model = recognizer.model();
            const Encoder & encoder = recognizer.encoder();
            const NemoFrontend & frontend = recognizer.frontend();
            const size_t frame = (size_t) frontend.hop_length() * (size_t) encoder.subsampling_factor();
            const int64_t mels = frontend.mels(), width = encoder.d_model();
            // The encoder's bounds are fastconformer-encoder-check's, whose measurements they rest on. The window adds
            // a mask that leaves a weight of exactly 0 where NeMo's leaves exp(-10000), and subtracts the hidden taps
            // after the whole convolution as NeMo does, so a window departs from NeMo no more than a whole utterance.
            const bool float32 = is_cpu_backend(backend) && model.tensor("blk.0.ff1_up.weight")->type == GGML_TYPE_F32;
            const double threshold_db = float32 ? 80 : 25;
            std::printf("encoder output threshold: %.0f dB\n", threshold_db);
            std::vector<DecodeOn> places{DecodeOn::Cpu};
            if (!recognizer.on_cpu()) places.push_back(DecodeOn::Device);
            ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
            for (const auto & d : stream_dumps(args[2], model)) {
                const Window window = dump_window(d);
                const int mode = dump_mode(recognizer, d);
                const std::vector<float> voiceprint = dump_voiceprint(d);
                const Npy audio = read_npy((d / "audio.npy").u8string());
                const Npy steps = read_npy((d / "steps.npy").u8string());
                std::printf("%s%s%s (%.2f s, chunk %d, right %d, left %d frames)\n",
                            d.lexically_relative(std::filesystem::u8path(args[2])).u8string().c_str(),
                            mode ? (", " + recognizer.modes()[(size_t) mode]).c_str() : "", voiceprint.empty() ? "" : ", focus",
                            (double) audio.f32.size() / recognizer.sample_rate(),
                            window.chunk, window.right, window.left);
                if (window.left != (int) model.u32("fastconformer.unified.left")) {
                    std::printf("  the dump's left context is not the file's\n");
                    ok = false;
                    continue;
                }

                // The steps: the buffer's start, size, audio and left context, and the frames it decodes.
                const std::vector<BufferStep> got = buffer_steps(audio.f32.size(), window, frame);
                bool same = (int64_t) got.size() == steps.shape[0] && steps.shape[1] == 5;
                for (size_t i = 0; same && i < got.size(); i++) {
                    const int32_t * want = &steps.i32[i * 5];
                    const int64_t frames = frontend.frames(got[i].valid), t = frames > 0 ? encoder.subsampled_frames(frames) : 0;
                    const int64_t decoded = std::max<int64_t>(0, got[i].last ? t - got[i].offset : window.chunk);
                    same = (int64_t) got[i].start == want[0] && (int64_t) got[i].size == want[1] && (int64_t) got[i].valid == want[2] &&
                           got[i].offset == want[3] && decoded == want[4];
                    if (!same) {
                        std::printf("  step %zu: start %zu, size %zu, audio %zu, offset %lld, decoded %lld; want %d, %d, %d, %d, %d\n", i, got[i].start,
                                    got[i].size, got[i].valid, (long long) got[i].offset, (long long) decoded, want[0], want[1], want[2], want[3], want[4]);
                    }
                }
                std::printf("  %zu steps: %s\n", got.size(), same ? "equal" : "DIFFER");
                ok = ok && same;
                if (!same) continue;

                // Two steps' buffers: their features from the audio, then the encoder from the dump's features.
                const Npy chosen = read_npy((d / "buffer_steps.npy").u8string());
                const Npy buffer_frames = read_npy((d / "buffer_frames.npy").u8string());
                const Npy buffer_mels = read_npy((d / "buffer_mels.npy").u8string());
                const Npy buffer_encoded = read_npy((d / "buffer_encoded.npy").u8string());
                size_t mel_at = 0, encoded_at = 0;
                for (size_t k = 0; k < chosen.i32.size(); k++) {
                    const BufferStep & step = got[(size_t) chosen.i32[k]];
                    const int64_t frames = buffer_frames.i32[k], t = encoder.subsampled_frames(frames);
                    const std::vector<float> samples(audio.f32.begin() + (ptrdiff_t) step.start, audio.f32.begin() + (ptrdiff_t) (step.start + step.valid));
                    const std::vector<float> features = frontend.features(samples);
                    const std::vector<float> want_features(buffer_mels.f32.begin() + (ptrdiff_t) mel_at,
                                                           buffer_mels.f32.begin() + (ptrdiff_t) (mel_at + (size_t) (frames * mels)));
                    std::printf("  step %d (offset %lld, %lld frames, %lld after subsampling)\n", chosen.i32[k], (long long) step.offset,
                                (long long) frames, (long long) t);
                    if (frontend.frames(samples.size()) != frames) {
                        std::printf("    the buffer gives %lld frames\n", (long long) frontend.frames(samples.size()));
                        ok = false;
                        break;
                    }
                    const Diff df = compare(features, want_features);
                    print_diff("    features", df);
                    Graph g;
                    const PlacedWindow placed{window, step.offset};
                    ggml_tensor * out = encoder.build(g, want_features, frames, nullptr, voiceprint, &placed);
                    g.output(out);
                    g.compute(backend, allocr);
                    const Diff de = compare(Graph::read(out).data(), &buffer_encoded.f32[encoded_at], (size_t) (t * width));
                    print_diff("    encoder output", de);
                    // A buffer's features are the frontend's of its audio, whose bound is fastconformer-frontend-check's.
                    ok = ok && df.snr_db > 90 && de.snr_db > threshold_db;
                    mel_at += (size_t) (frames * mels);
                    encoded_at += (size_t) (t * width);
                }
                if (mel_at != buffer_mels.f32.size() || encoded_at != buffer_encoded.f32.size()) {
                    std::printf("  the buffers' frames do not add up to the dump's\n");
                    ok = false;
                }

                // The whole stream from the audio.
                const std::vector<int32_t> want_ids = read_npy((d / "ids.npy").u8string()).i32;
                const std::vector<int32_t> want_frames32 = read_npy((d / "token_frames.npy").u8string()).i32;
                const std::vector<int64_t> want_frames(want_frames32.begin(), want_frames32.end());
                const std::string want_text = dump_text(d / "text.txt");
                for (const DecodeOn on : places) {
                    Stream stream(recognizer, window, recognizer.decodings().front(), mode, on, voiceprint);
                    stream.push(audio.f32.data(), audio.f32.size());
                    stream.end();
                    const Decoding & decoding = stream.decoding();
                    const std::string text = recognizer.text(decoding);
                    const bool ids = decoding.ids == want_ids, frames = decoding.frames == want_frames, texts = text == want_text;
                    std::printf("  stream decoded on the %s: ids %s, frames %s, text %s\n", on == DecodeOn::Cpu ? "cpu" : "device", ids ? "equal" : "DIFFER",
                                frames ? "equal" : "DIFFER", texts ? "equal" : "DIFFERS");
                    if (!frames) std::printf("    got%s\n    want%s\n", frames_text(decoding.frames).c_str(), frames_text(want_frames).c_str());
                    if (!texts) std::printf("    got  %s\n    want %s\n", text.c_str(), want_text.c_str());
                    ok = ok && ids && frames && texts;
                }
            }
            ggml_gallocr_free(allocr);
        }
        ggml_backend_free(backend);
        return ok ? 0 : 1;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
