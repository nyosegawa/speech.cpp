// Checks Haas-ASR's buffered stream with a custom vocabulary (StreamSession with a vocabulary, boosting.StreamGuard) on
// each dump of reference/fastconformer/dump.py --stream --words, in the order data flows. First from the dump's own
// encoder output of the frames each step decodes: the decodings without and with the words, continued from step to
// step, whether the audio heard has speech and the text the guard settles after each step must be Haas-ASR's exactly,
// decoded on the CPU's copy of the decoding's tensors and, on a GPU, on the GPU. Then the whole stream from the dump's
// audio, pushed up to one sample past each step's buffer, so that each push completes one step, and then the rest of it
// pushed and ended: the same after each step, the settled text growing by prefixes, and the text at the end. The dumps
// are the words/<vocabulary>/ folders of the stream dumps under <reference out dir>/<its general.name>/, each decoded in
// the transcript mode its meta.json names.
//
// usage: fastconformer-stream-words-check <model.gguf> <reference out dir> [gpu|cpu|device name]

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <optional>
#include <stdexcept>

#include "args.h"
#include "backend.h"
#include "dump-mode.h"
#include "fastconformer/buffered.h"
#include "fastconformer/guard.h"
#include "fastconformer/layout.h"
#include "fastconformer/recognizer.h"
#include "fastconformer/words-stream.h"
#include "json-reader.h"
#include "npy.h"
#include "reference-dumps.h"
#include "weight-types.h"

using namespace fastconformer;

namespace {

/** The words/<vocabulary>/ folders of the stream dumps under <root>/<general.name>/, sorted. */
std::vector<std::filesystem::path> words_dumps(const std::string & root, const ModelFile & model) {
    const std::filesystem::path dir = std::filesystem::u8path(root) / std::filesystem::u8path(model.str("general.name"));
    std::vector<std::filesystem::path> dumps;
    if (std::filesystem::is_directory(dir)) {
        for (const auto & e : std::filesystem::recursive_directory_iterator(dir, std::filesystem::directory_options::follow_directory_symlink)) {
            const std::filesystem::path p = e.path();
            if (e.is_regular_file() && p.filename() == "meta.json" && p.parent_path().parent_path().filename() == "words" &&
                std::filesystem::is_regular_file(p.parent_path().parent_path().parent_path() / "steps.npy")) {
                dumps.push_back(p.parent_path());
            }
        }
    }
    std::sort(dumps.begin(), dumps.end());
    if (dumps.empty()) throw std::runtime_error("no dump of reference/fastconformer/dump.py --stream --words is under " + dir.u8string());
    return dumps;
}

const JsonValue & at(const JsonValue & object, const std::string & name) {
    const JsonValue * v = object.member(name);
    if (!v) throw std::runtime_error("a meta.json of dump.py --stream --words lacks " + name);
    return *v;
}

/** Where a stream's texts after each step first depart from Haas-ASR's. */
struct Departures {
    std::optional<size_t> plain, boosted, speech, settled, shrank;
    std::string got_boosted, got_settled, before;

    void step(size_t k, const JsonValue & want, const std::string & p, const std::string & b, bool heard, const std::string & text) {
        if (!plain && p != at(want, "plain").text) plain = k;
        if (!boosted && b != at(want, "boosted").text) {
            boosted = k;
            got_boosted = b;
        }
        if (!speech && heard != at(want, "speech").boolean) speech = k;
        if (!settled && text != at(want, "text").text) {
            settled = k;
            got_settled = text;
        }
        if (!shrank && text.compare(0, before.size(), before) != 0) shrank = k;
        before = text;
    }

    bool none() const { return !plain && !boosted && !speech && !settled && !shrank; }

    void print(const std::string & what, const std::vector<JsonValue> & want) const {
        const auto first = [](const std::optional<size_t> & k) { return k ? "DIFFER from step " + std::to_string(*k) : std::string("equal"); };
        std::printf("  %s: plain %s, boosted %s, speech %s, settled %s, %s\n", what.c_str(), first(plain).c_str(), first(boosted).c_str(),
                    first(speech).c_str(), first(settled).c_str(), shrank ? "SHRANK" : "grew by prefixes");
        if (boosted) std::printf("    step %zu boosted got  %s\n    step %zu boosted want %s\n", *boosted, got_boosted.c_str(), *boosted,
                                 at(want[*boosted], "boosted").text.c_str());
        if (settled) std::printf("    step %zu got  %s\n    step %zu want %s\n", *settled, got_settled.c_str(), *settled,
                                 at(want[*settled], "text").text.c_str());
    }
};

}  // namespace

int main(int argc, char ** argv) {
    const std::vector<std::string> args = utf8_args(argc, argv);
    if (args.size() < 3) {
        std::fprintf(stderr, "usage: %s <model.gguf> <reference out dir> [gpu|cpu|device name]\n", args[0].c_str());
        return 2;
    }
    try {
        if (!takes_weights(args[1], layout, {"F32", "F16"}, "it wants Haas-ASR's tokens, which other weights can change")) return 2;
        ggml_backend_t backend = init_backend(args.size() > 3 ? args[3] : "");
        std::printf("backend: %s\n", ggml_backend_name(backend));
        bool ok = true;
        size_t cases = 0;
        {
            Recognizer recognizer(args[1], backend, default_threads());
            const WordsModel * words = recognizer.words();
            if (!words || !recognizer.buffered()) throw std::runtime_error(args[1] + " does not stream with a custom vocabulary; give Haas-ja-v1.5");
            const NemoFrontend & frontend = recognizer.frontend();
            const Encoder & encoder = recognizer.encoder();
            const size_t frame = (size_t) frontend.hop_length() * (size_t) encoder.subsampling_factor();
            const std::string name = recognizer.decodings().front();
            std::vector<DecodeOn> places{DecodeOn::Cpu};
            if (!recognizer.on_cpu()) places.push_back(DecodeOn::Device);
            ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
            for (const auto & w : words_dumps(args[2], recognizer.model())) {
                const std::filesystem::path d = w.parent_path().parent_path();
                const JsonValue meta = parse_json(dump_text(w / "meta.json"));
                const JsonValue & v = at(meta, "vocabulary");
                const JsonValue & win = at(meta, "window");
                const Window window{std::stoi(at(win, "left").text), std::stoi(at(win, "chunk").text), std::stoi(at(win, "right").text)};
                std::vector<std::string> entries;
                for (const JsonValue & word : at(v, "words").items) entries.push_back(word.text);
                const JsonValue & alpha = at(v, "alpha");
                const std::optional<float> given = alpha.kind == JsonValue::Kind::Null ? std::nullopt : std::optional<float>(std::stof(alpha.text));
                const Vocabulary vocabulary(entries, given, words->default_alpha());
                const bool guard = at(v, "guard").boolean;
                const std::vector<JsonValue> & want = at(meta, "steps").items;
                const std::string want_text = at(meta, "text").text;
                const int mode = dump_mode(recognizer, d);
                const std::vector<float> voiceprint = dump_voiceprint(d);
                const std::vector<float> audio = read_npy((d / "audio.npy").u8string()).f32;
                const Npy dumped_steps = read_npy((d / "steps.npy").u8string());
                const std::vector<BufferStep> steps = buffer_steps(audio.size(), window, frame);
                cases++;
                std::printf("%s (chunk %d, right %d frames, %zu steps)\n", w.lexically_relative(std::filesystem::u8path(args[2])).u8string().c_str(),
                            window.chunk, window.right, steps.size());
                if (want.size() != steps.size() || dumped_steps.shape[0] != (int64_t) steps.size()) {
                    std::printf("  Haas-ASR settled %zu steps and --stream took %lld\n", want.size(), (long long) dumped_steps.shape[0]);
                    ok = false;
                    continue;
                }
                // Where each step's frames start among the dump's encoder output.
                std::vector<size_t> first_frame{0};
                for (size_t k = 0; k < steps.size(); k++) first_frame.push_back(first_frame.back() + (size_t) dumped_steps.i32[k * 5 + 4]);

                // The decodings and the guard from the dump's encoder output.
                const Npy encoded = read_npy((d / "words" / "encoded.npy").u8string());
                if (encoded.shape[0] != (int64_t) first_frame.back()) throw std::runtime_error(d.u8string() + "/words/encoded.npy holds other frames than the steps decode");
                Graph e;
                ggml_tensor * projected = recognizer.joint().project_encoder(e.ctx(), e.input(encoded.f32, encoded.shape[1], encoded.shape[0]));
                e.output(projected);
                e.compute(backend, allocr);
                const std::vector<float> rows = Graph::read(projected);
                const size_t width = (size_t) recognizer.joint().hidden();
                const BoostingTree tree = words->tree(vocabulary);
                const Boost boost{tree, vocabulary.alpha()};
                bool from_frames = true;
                for (const DecodeOn on : places) {
                    std::unique_ptr<DecodingStream> plain = recognizer.start_decoding(name, on, mode);
                    std::unique_ptr<DecodingStream> boosted = recognizer.start_decoding(name, on, mode, &boost);
                    StreamGuard settled(vocabulary, guard);
                    size_t heard = 0;
                    bool speech = false;
                    Departures found;
                    for (size_t k = 0; k < steps.size(); k++) {
                        const float * step_rows = rows.data() + first_frame[k] * width;
                        const size_t n = first_frame[k + 1] - first_frame[k];
                        plain->push(step_rows, n);
                        boosted->push(step_rows, n);
                        const size_t stop = std::min(steps[k].start + steps[k].size, audio.size());
                        if (!speech && stop > heard) {
                            speech = has_speech(std::vector<float>(audio.begin() + (ptrdiff_t) heard, audio.begin() + (ptrdiff_t) stop),
                                                words->speech_rms(), (size_t) words->speech_frame());
                        }
                        heard = std::max(heard, stop);
                        if (steps[k].last) {
                            plain->end();
                            boosted->end();
                        }
                        const std::string p = words_text(recognizer.detokenizer(), plain->decoding().ids);
                        const std::string b = words_text(recognizer.detokenizer(), boosted->decoding().ids);
                        const std::string & text = steps[k].last ? settled.finish(p, b, speech) : settled.update(p, b, speech);
                        found.step(k, want[k], p, b, speech, text);
                    }
                    found.print(std::string("from the dump's encoder output, decoded on the ") + (on == DecodeOn::Cpu ? "cpu" : "device"), want);
                    from_frames = from_frames && found.none() && settled.text() == want_text;
                }
                ok = ok && from_frames;

                // The whole stream from the audio.
                for (const DecodeOn on : places) {
                    WordsStream stream(recognizer, window, name, mode, on, voiceprint, vocabulary, guard);
                    size_t pushed = 0;
                    Departures found;
                    for (size_t k = 0; k < steps.size(); k++) {
                        // A step before the last is computed once a sample past its buffer has arrived; the last at the end.
                        const size_t through = steps[k].last ? audio.size() : steps[k].start + steps[k].size + 1;
                        stream.push(audio.data() + pushed, through - pushed);
                        pushed = through;
                        if (steps[k].last) stream.end();
                        found.step(k, want[k], stream.plain(), stream.boosted(), stream.speech(), stream.text());
                    }
                    const bool texts = stream.text() == want_text;
                    found.print(std::string("from the audio, decoded on the ") + (on == DecodeOn::Cpu ? "cpu" : "device") + ", text " +
                                    (texts ? "equal" : "DIFFERS"),
                                want);
                    if (!texts) std::printf("    got  %s\n    want %s\n", stream.text().c_str(), want_text.c_str());
                    ok = ok && found.none() && texts;
                }
            }
            ggml_gallocr_free(allocr);
        }
        ggml_backend_free(backend);
        std::printf("%zu vocabularies of streams: %s\n", cases, ok ? "pass" : "FAIL");
        return ok ? 0 : 1;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
