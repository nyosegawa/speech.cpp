// Checks chibi-asr-v2's decoder, joiner and searches against the package on each dump of reference/chibi-asr-v2/dump.py,
// in the order data flows: the decoder on the dump's contexts; the joiner on the dump's encoder output and decoder
// outputs; then each search of the dump, greedy search and beam search of 4 and 8 hypotheses, with full context and in a
// stream, without words and with them: its tokens and texts from the dump's encoder output, on the CPU's copy of the
// transducer's tensors and on a GPU on the GPU too, the tokens after each chunk of a stream, of which those settled must
// be the first of all later ones; and its text from the dump's audio, with the fillers and without them, a stream's given in
// pieces of several lengths, for which a GPU, whose encoder rounds to half precision, may also find the text the dump gives
// as a near tie. The dumps are those of the model, in <reference out dir>/<its general.name>/.
//
// usage: chibi-asr-v2-transducer-check <model.gguf> <reference out dir> [gpu|cpu|device name]

#include <algorithm>
#include <cstdio>
#include <sstream>
#include <string>
#include <vector>

#include "args.h"
#include "backend.h"
#include "chibi-asr-v2/layout.h"
#include "chibi-asr-v2/recognizer.h"
#include "compare.h"
#include "npy.h"
#include "reference-dumps.h"
#include "weight-types.h"

using namespace chibi_asr_v2;

namespace {

std::string ids_text(const std::vector<int32_t> & ids) {
    std::string s;
    for (int32_t id : ids) s += " " + std::to_string(id);
    return s;
}

/** Whether `ids` are `want`, printed with what differs. */
bool same_ids(const std::string & what, const std::vector<int32_t> & ids, const std::vector<int32_t> & want) {
    if (ids == want) return true;
    std::printf("  %s: ids DIFFER\n    got %s\n    want%s\n", what.c_str(), ids_text(ids).c_str(), ids_text(want).c_str());
    return false;
}

bool same_text(const std::string & what, const std::string & text, const std::string & want, const std::string & tie = "") {
    if (text == want) return true;
    if (!tie.empty() && text == tie) {
        std::printf("  %s: the text of the package's second hypothesis, a near tie\n", what.c_str());
        return true;
    }
    std::printf("  %s: text DIFFERS\n    got  %s\n    want %s\n", what.c_str(), text.c_str(), want.c_str());
    return false;
}

/** Whether `ids` begins with `first`. */
bool begins(const std::vector<int32_t> & ids, const std::vector<int32_t> & first) {
    return first.size() <= ids.size() && std::equal(first.begin(), first.end(), ids.begin());
}

/** The dump's encoder output `out`, projected for the joiner. */
std::vector<float> projected(Recognizer & recognizer, const Npy & out, ggml_gallocr_t allocr) {
    const int64_t width = out.shape.back();
    Graph g;
    ggml_tensor * rows = recognizer.encoder().project(g.ctx(), g.input(out.f32, width, (int64_t) out.f32.size() / width));
    g.output(rows);
    g.compute(recognizer.backend(), allocr);
    return Graph::read(rows);
}

/** A stream of `samples` given in pieces of `piece`; its settled text must only grow and be the start of the result. */
bool stream_text(const std::string & what, Recognizer & recognizer, const Request & request, const std::vector<float> & samples, size_t piece,
                 const std::string & want, const std::string & tie) {
    Stream stream(recognizer, request);
    std::string settled;
    bool grows = true;
    const auto check = [&] {
        grows = grows && stream.settled().compare(0, settled.size(), settled) == 0;
        settled = stream.settled();
    };
    for (size_t at = 0; at < samples.size(); at += piece) {
        stream.push(&samples[at], std::min(piece, samples.size() - at));
        check();
    }
    stream.end();
    check();
    const std::string text = stream.recognition().text;
    if (!grows || text.compare(0, settled.size(), settled) != 0) {
        std::printf("  %s: the settled text changed: %s\n", what.c_str(), settled.c_str());
        return false;
    }
    return same_text(what, text, want, tie);
}

}  // namespace

int main(int argc, char ** argv) {
    const std::vector<std::string> args = utf8_args(argc, argv);
    if (args.size() < 3) {
        std::fprintf(stderr, "usage: %s <model.gguf> <reference out dir> [gpu|cpu|device name]\n", args[0].c_str());
        return 2;
    }
    try {
        if (!takes_weights(args[1], layout, {"F32"}, "it wants the package's tokens, which it computes in float32")) return 2;
        ggml_backend_t backend = init_backend(args.size() > 3 ? args[3] : "");
        std::printf("backend: %s\n", ggml_backend_name(backend));
        bool ok = true;
        {
            Recognizer recognizer(args[1], backend, default_threads());
            const StatelessTransducer & t = recognizer.places().transducer();
            const int64_t width = t.width();
            std::vector<DecodeOn> places{DecodeOn::Cpu};
            if (!recognizer.places().on_cpu()) places.push_back(DecodeOn::Device);
            ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
            for (const auto & d : reference_dumps(args[2], recognizer.model())) {
                const auto dump = [&](const std::string & name) { return read_npy((d / (name + ".npy")).u8string()); };
                const std::vector<float> audio = dump("audio").f32;
                const std::vector<float> whole = projected(recognizer, dump("full_encoded"), allocr), stream = projected(recognizer, dump("stream_encoded"), allocr);
                std::printf("%s (%.2f s)\n", d.filename().u8string().c_str(), (double) audio.size() / recognizer.sample_rate());

                const Npy contexts = dump("decoder_contexts"), decoder_output = dump("decoder_output"), joint_output = dump("joint_output");
                std::vector<StatelessContext> heard;
                for (size_t i = 0; i < contexts.i32.size(); i += 2) heard.push_back({contexts.i32[i], contexts.i32[i + 1]});
                Graph gd;
                ggml_tensor * decoded = t.decoder(gd, heard);
                gd.output(decoded);
                gd.compute(backend, allocr);
                const Diff dd = compare(Graph::read(decoded), decoder_output.f32);
                print_diff("  decoder", dd);
                Graph gj;
                const std::vector<int32_t> steps = dump("joint_steps").i32;
                ggml_tensor * outputs = ggml_get_rows(gj.ctx(), gj.input(decoder_output.f32, width, decoder_output.shape[0]), gj.input(steps, (int64_t) steps.size()));
                ggml_tensor * logits = t.joiner(gj.ctx(), gj.input(whole, width, (int64_t) steps.size()), outputs);
                gj.output(logits);
                gj.compute(backend, allocr);
                const Diff dj = compare(Graph::read(logits), joint_output.f32);
                print_diff("  joiner logits", dj);
                // Measured on an Apple M5 on 2026-12-31, the least of 8 dumps: the decoder 144 dB and the joiner 143 dB on
                // the CPU, and 78 and 81 dB on Metal. A wrong group or tap falls far below.
                const double least = is_cpu_backend(backend) ? 100 : 50;
                ok = ok && dd.snr_db > least && dj.snr_db > least;

                int searches = 0, same = 0;
                for (const Context context : {Context::Whole, Context::Stream}) {
                    const std::string mode = context == Context::Whole ? "full" : "stream";
                    for (const Width & w : widths(recognizer.model())) {
                        for (const std::string words : {"", "-words"}) {
                            const std::string name = mode + "-beam" + std::to_string(w.beam) + words;
                            const auto dir = d / "search" / name;
                            const std::vector<int32_t> want = read_npy((dir / "ids.npy").u8string()).i32;
                            Request request;
                            request.beam = w.beam;
                            if (!words.empty()) {
                                std::istringstream lines(dump_text(dir / "words.txt"));
                                std::vector<std::string> list;
                                for (std::string line; std::getline(lines, line);) list.push_back(line);
                                request.words = recognizer.words(list, read_npy((dir / "score.npy").u8string()).f32[0]);
                            }
                            bool equal = true;
                            for (const DecodeOn on : places) {
                                request.on = on;
                                const std::string what = name + (on == DecodeOn::Cpu ? " on the cpu" : " on the device");
                                Search search = recognizer.search(context, request);
                                if (context == Context::Whole) {
                                    search.advance(whole);
                                } else {
                                    const std::vector<int32_t> partial = read_npy((dir / "partial_ids.npy").u8string()).i32;
                                    const std::vector<int32_t> ends = read_npy((dir / "partial_ends.npy").u8string()).i32;
                                    const size_t chunk = stream.size() / ends.size();
                                    for (size_t c = 0, first = 0; c < ends.size(); first = (size_t) ends[c++]) {
                                        search.advance(std::vector<float>(stream.begin() + (ptrdiff_t) (c * chunk), stream.begin() + (ptrdiff_t) ((c + 1) * chunk)));
                                        const std::vector<int32_t> so_far(partial.begin() + (ptrdiff_t) first, partial.begin() + ends[c]);
                                        equal = same_ids(what + ", chunk " + std::to_string(c), search.best().ids, so_far) && equal;
                                        if (!begins(want, search.settled().ids)) {
                                            std::printf("  %s, chunk %zu: the settled tokens change:%s\n", what.c_str(), c, ids_text(search.settled().ids).c_str());
                                            equal = false;
                                        }
                                    }
                                }
                                const std::vector<int32_t> ids = search.best().ids;
                                equal = same_ids(what, ids, want) && equal;
                                equal = same_text(what, recognizer.text(ids, true), dump_text(dir / "text.txt")) && equal;
                                equal = same_text(what + ", clean", recognizer.text(ids, false), dump_text(dir / "clean.txt")) && equal;
                            }
                            for (const bool fillers : {true, false}) {
                                request.fillers = fillers;
                                const std::string text = dump_text(dir / (fillers ? "text.txt" : "clean.txt")), what = name + (fillers ? "" : ", clean,") + " from the audio";
                                const auto second = dir / (fillers ? "text_tie.txt" : "clean_tie.txt");
                                const std::string tie = !is_cpu_backend(backend) && std::filesystem::exists(second) ? dump_text(second) : "";
                                if (context == Context::Whole) {
                                    equal = same_text(what, recognizer.transcribe(audio, request).text, text, tie) && equal;
                                    continue;
                                }
                                // 100 ms at a time, all of it at once, and pieces that no frame of features or chunk ends with; the
                                // fillers are taken out of the same tokens, whichever pieces brought them.
                                const std::vector<size_t> pieces = fillers ? std::vector<size_t>{1600, audio.size(), 7777} : std::vector<size_t>{1600};
                                for (const size_t piece : pieces) {
                                    equal = stream_text(what + " by " + std::to_string(piece), recognizer, request, audio, piece, text, tie) && equal;
                                }
                            }
                            searches++;
                            same += equal;
                        }
                    }
                }
                std::printf("  searches with the package's tokens and texts: %d of %d\n", same, searches);
                ok = ok && same == searches;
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
