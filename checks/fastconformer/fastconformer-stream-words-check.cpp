// Checks Haas-ASR's buffered stream with a custom vocabulary (StreamSession with a vocabulary, boosting.StreamGuard) on
// each dump of reference/fastconformer/dump.py --stream --words, in the order data flows. First from the dump's own
// encoder output of the frames each step decodes: the decodings without and with the words, continued from step to
// step, whether the audio heard has speech and the text the guard settles after each step must be Haas-ASR's exactly,
// decoded on the CPU's copy of the decoding's tensors and, on a GPU, on the GPU. Then the whole stream from the dump's
// audio, pushed up to one sample past each step's buffer, so that each push completes one step, and then the rest of it
// pushed and ended: the same after each step, the settled text growing by prefixes, and the text at the end. Each
// stream is encoded once, from the dump's encoder output or from the audio, and decoded with every vocabulary of its
// dump in every place. The dumps are the words/<vocabulary>/ folders of the stream dumps under <reference out
// dir>/<its general.name>/, each decoded in the transcript mode its meta.json names.
//
// Where a decoding's tokens part from Haas-ASR's, the check finds the evaluation of the joint where they part, by
// evaluating this device's joint on the frames the decoding was given and Haas-ASR's prediction outputs at each
// evaluation Haas-ASR's decoding took: the first where the label or the duration this device's joint chooses is not
// Haas-ASR's. Where Haas-ASR's choice there leads this device's by less than the device's largest error in the
// log-probabilities of the head that decided it, the tokens or the durations, the parting is a near tie, which rounding
// decides either way, reported and taken with the stream's texts; any other parting fails.
//
// usage: fastconformer-stream-words-check <model.gguf> <reference out dir> [gpu|cpu|device name]

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>

#include "args.h"
#include "backend.h"
#include "dump-mode.h"
#include "fastconformer/buffered.h"
#include "fastconformer/guard.h"
#include "fastconformer/layout.h"
#include "fastconformer/recognizer.h"
#include "fastconformer/stream.h"
#include "fastconformer/words-stream.h"
#include "json-reader.h"
#include "npy.h"
#include "reference-dumps.h"
#include "weight-types.h"

using namespace fastconformer;

namespace {

/** The words/<vocabulary>/ folders of the stream dumps under <root>/<general.name>/, by the stream dump they are of. */
std::map<std::filesystem::path, std::vector<std::filesystem::path>> words_dumps(const std::string & root, const ModelFile & model) {
    const std::filesystem::path dir = std::filesystem::u8path(root) / std::filesystem::u8path(model.str("general.name"));
    std::map<std::filesystem::path, std::vector<std::filesystem::path>> dumps;
    if (std::filesystem::is_directory(dir)) {
        for (const auto & e : std::filesystem::recursive_directory_iterator(dir, std::filesystem::directory_options::follow_directory_symlink)) {
            const std::filesystem::path p = e.path();
            const std::filesystem::path stream = p.parent_path().parent_path().parent_path();
            if (e.is_regular_file() && p.filename() == "meta.json" && p.parent_path().parent_path().filename() == "words" &&
                std::filesystem::is_regular_file(stream / "steps.npy")) {
                dumps[stream].push_back(p.parent_path());
            }
        }
    }
    for (auto & [stream, words] : dumps) std::sort(words.begin(), words.end());
    if (dumps.empty()) throw std::runtime_error("no dump of reference/fastconformer/dump.py --stream --words is under " + dir.u8string());
    return dumps;
}

const JsonValue & at(const JsonValue & object, const std::string & name) {
    const JsonValue * v = object.member(name);
    if (!v) throw std::runtime_error("a meta.json of dump.py --stream --words lacks " + name);
    return *v;
}

std::vector<float> log_softmax(const std::vector<float> & logits, int classes) {
    std::vector<float> out(logits.size());
    for (size_t r = 0; r < logits.size() / (size_t) classes; r++) {
        const float * row = &logits[r * classes];
        double top = row[0];
        for (int c = 1; c < classes; c++) top = std::max(top, (double) row[c]);
        double sum = 0;
        for (int c = 0; c < classes; c++) sum += std::exp((double) row[c] - top);
        const double log_sum = top + std::log(sum);
        for (int c = 0; c < classes; c++) out[r * classes + c] = (float) ((double) row[c] - log_sum);
    }
    return out;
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

/** The evaluations of the joint one of Haas-ASR's decodings took (dump.py's plain.npy or boosted.npy). */
struct Path {
    std::vector<int32_t> frame, output, joint, label;

    explicit Path(const std::filesystem::path & file) {
        const Npy p = read_npy(file.u8string());
        if (p.shape.size() != 2 || p.shape[1] != 4) throw std::runtime_error(file.u8string() + " is not [evaluations, 4]");
        for (int64_t e = 0; e < p.shape[0]; e++) {
            frame.push_back(p.i32[(size_t) (e * 4)]);
            output.push_back(p.i32[(size_t) (e * 4 + 1)]);
            joint.push_back(p.i32[(size_t) (e * 4 + 2)]);
            label.push_back(p.i32[(size_t) (e * 4 + 3)]);
        }
    }
};

/** The joint outputs and prediction outputs of a stream dump's decodings (words/joint/). */
struct JointDump {
    Npy pred_output, joint_output;
};

/** What the check knows of a decoding where it is judged. */
struct Judged {
    bool same = true, near_tie = false;
};

/**
 * Judges a decoding of this device, `got`, against Haas-ASR's `path`, as the head of this file says: the same tokens on
 * the same frames, or a parting at a near tie, after which the tokens before it must be Haas-ASR's. `rows` are the frames
 * the decoding was given, projected for the joint, and `boost` the words it boosted, or null.
 */
Judged judge(Recognizer & recognizer, DecodeOn on, const std::vector<float> & rows, const JointDump & dump, const Path & path,
             const Decoding & got, const Boost * boost, const std::string & what) {
    const int blank = (int) recognizer.model().u32("fastconformer.decoder.blank_id");
    const std::vector<int32_t> durations = recognizer.model().i32_array("fastconformer.decoder.tdt.durations");
    const int classes = (int) dump.joint_output.shape[1], n_durations = (int) durations.size();
    if (classes != blank + 1 + n_durations) throw std::runtime_error("words/joint/joint_output.npy holds rows of another size than the joint's");
    std::vector<int32_t> ids;
    std::vector<int64_t> frames;
    for (size_t e = 0; e < path.label.size(); e++) {
        if (path.label[e] == blank) continue;
        ids.push_back(path.label[e]);
        frames.push_back(path.frame[e]);
    }
    Judged out;
    out.same = got.ids == ids && got.frames == frames;
    if (out.same) return out;

    // This device's joint at each of Haas-ASR's evaluations, on the frames the decoding was given.
    const auto [joint, backend] = recognizer.joint(on);
    const int64_t width = joint->hidden(), evaluations = (int64_t) path.frame.size();
    ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    Graph j;
    ggml_tensor * frames_in = ggml_get_rows(j.ctx(), j.input(rows, width, (int64_t) rows.size() / width), j.input(path.frame, evaluations));
    ggml_tensor * steps_in = joint->project_prediction(j.ctx(), j.input(dump.pred_output.f32, dump.pred_output.shape[1], dump.pred_output.shape[0]));
    steps_in = ggml_get_rows(j.ctx(), steps_in, j.input(path.output, evaluations));
    ggml_tensor * logits = joint->build(j.ctx(), frames_in, steps_in);
    j.output(logits);
    j.compute(backend, allocr);
    const std::vector<float> device = log_softmax(Graph::read(logits), classes);
    ggml_gallocr_free(allocr);

    std::vector<float> bonus, fused((size_t) blank);
    std::vector<int32_t> reached;
    if (boost) boost->tree.advance(BoostingTree::kStart, bonus, reached);
    // The label of a row: the argmax of the tokens and the blank, or where it is a token and words are boosted, the
    // argmax of the tokens' scores with their bonuses, as TdtDecoder rounds them.
    const auto fuse = [&](const float * row) {
        for (int i = 0; i < blank; i++) fused[(size_t) i] = row[i] + bonus[(size_t) i] * boost->alpha;
        return fused;
    };
    const auto label_of = [&](const float * row) {
        const int raw = first_argmax(row, blank + 1);
        return raw == blank || !boost ? raw : first_argmax(fuse(row).data(), blank);
    };
    size_t emitted = 0;
    for (int64_t e = 0; e < evaluations; e++) {
        const float * want = &dump.joint_output.f32[(size_t) path.joint[(size_t) e] * (size_t) classes];
        const float * ours = &device[(size_t) e * (size_t) classes];
        const int want_label = path.label[(size_t) e], our_label = label_of(ours);
        const int want_duration = first_argmax(want + blank + 1, n_durations), our_duration = first_argmax(ours + blank + 1, n_durations);
        const auto jump = [&](int label, int duration) { return label == blank ? std::max(durations[(size_t) duration], 1) : durations[(size_t) duration]; };
        const bool label_parts = our_label != want_label;
        if (label_parts || jump(want_label, want_duration) != jump(our_label, our_duration)) {
            // The head that decided the parting, and Haas-ASR's lead there: between the blank and a token, or between
            // tokens with their bonuses, or between durations.
            double margin = 0, error = 0;
            int first = 0, last = blank + 1;
            const int want_raw = first_argmax(want, blank + 1), our_raw = first_argmax(ours, blank + 1);
            if (!label_parts) {
                margin = (double) want[blank + 1 + want_duration] - want[blank + 1 + our_duration];
                first = blank + 1;
                last = classes;
            } else if ((want_raw == blank) != (our_raw == blank) || !boost) {
                margin = (double) want[want_raw] - want[our_raw];
            } else {
                const std::vector<float> scores = fuse(want);
                margin = (double) scores[(size_t) want_label] - scores[(size_t) our_label];
            }
            for (int c = first; c < last; c++) error = std::max(error, std::fabs((double) want[c] - ours[c]));
            // The decoding's tokens before the parting must be Haas-ASR's, or it parted elsewhere.
            const bool before = got.ids.size() >= emitted && std::equal(ids.begin(), ids.begin() + (ptrdiff_t) emitted, got.ids.begin()) &&
                                std::equal(frames.begin(), frames.begin() + (ptrdiff_t) emitted, got.frames.begin());
            // Haas-ASR's choice is the largest of its scores, so that a lead below 0 is a score this check reads otherwise.
            out.near_tie = before && margin >= 0 && margin < error;
            std::printf("    %s parts at frame %d after %zu tokens, by its %s: Haas-ASR's %d leads this device's %d by %.6f, its error there %.6f%s\n",
                        what.c_str(), path.frame[(size_t) e], emitted, label_parts ? "label" : "duration",
                        label_parts ? want_label : durations[(size_t) want_duration], label_parts ? our_label : durations[(size_t) our_duration],
                        margin, error, out.near_tie ? ": a near tie" : before ? "" : ", but its tokens part before");
            return out;
        }
        if (want_label != blank) {
            emitted++;
            if (boost) boost->tree.advance(reached[(size_t) want_label], bonus, reached);
        }
    }
    std::printf("    %s PARTS from Haas-ASR's tokens where this device's joint chooses as Haas-ASR's at every evaluation\n", what.c_str());
    return out;
}

/** A vocabulary of a stream dump, with what Haas-ASR's stream gave. */
struct Case {
    std::filesystem::path dir;
    Vocabulary vocabulary;
    bool guard;
    std::vector<JsonValue> want;
    std::string want_text;
    Path plain, boosted;
};

/**
 * The verdict of a stream: its texts as Haas-ASR's, or a decoding that parts at a near tie, none that parts otherwise,
 * and the speech heard as Haas-ASR heard it, which no decoding changes.
 */
bool verdict(const Departures & found, bool texts, const Judged & plain, const Judged & boosted) {
    if (plain.same && boosted.same) return found.none() && texts;
    return !found.speech && (plain.same || plain.near_tie) && (boosted.same || boosted.near_tie);
}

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
        size_t cases = 0, taken = 0;
        {
            Recognizer recognizer(args[1], backend, default_threads());
            const WordsModel * words = recognizer.words();
            if (!words || !recognizer.buffered()) throw std::runtime_error(args[1] + " does not stream with a custom vocabulary; give Haas-ja-v1.5");
            const NemoFrontend & frontend = recognizer.frontend();
            const Encoder & encoder = recognizer.encoder();
            const size_t frame = (size_t) frontend.hop_length() * (size_t) encoder.subsampling_factor();
            const size_t width = (size_t) recognizer.joint().hidden();
            const std::string name = recognizer.decodings().front();
            std::vector<DecodeOn> places{DecodeOn::Cpu};
            if (!recognizer.on_cpu()) places.push_back(DecodeOn::Device);
            const auto place_name = [](DecodeOn on) { return std::string(on == DecodeOn::Cpu ? "cpu" : "device"); };
            ggml_gallocr_t allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
            for (const auto & [d, folders] : words_dumps(args[2], recognizer.model())) {
                std::vector<Case> vocabularies;
                std::optional<Window> window;
                for (const auto & w : folders) {
                    const JsonValue meta = parse_json(dump_text(w / "meta.json"));
                    const JsonValue & v = at(meta, "vocabulary");
                    const JsonValue & win = at(meta, "window");
                    const Window own{std::stoi(at(win, "left").text), std::stoi(at(win, "chunk").text), std::stoi(at(win, "right").text)};
                    if (window && (window->left != own.left || window->chunk != own.chunk || window->right != own.right)) {
                        throw std::runtime_error(w.u8string() + " has another window than the other vocabularies of its stream");
                    }
                    window = own;
                    std::vector<std::string> entries;
                    for (const JsonValue & word : at(v, "words").items) entries.push_back(word.text);
                    const JsonValue & alpha = at(v, "alpha");
                    const std::optional<float> given = alpha.kind == JsonValue::Kind::Null ? std::nullopt : std::optional<float>(std::stof(alpha.text));
                    vocabularies.push_back({w, Vocabulary(entries, given, words->default_alpha()), at(v, "guard").boolean, at(meta, "steps").items,
                                            at(meta, "text").text, Path(w / "plain.npy"), Path(w / "boosted.npy")});
                }
                const int mode = dump_mode(recognizer, d);
                const std::vector<float> voiceprint = dump_voiceprint(d);
                const std::vector<float> audio = read_npy((d / "audio.npy").u8string()).f32;
                const Npy dumped_steps = read_npy((d / "steps.npy").u8string());
                const std::vector<BufferStep> steps = buffer_steps(audio.size(), *window, frame);
                const JointDump joints{read_npy((d / "words" / "joint" / "pred_output.npy").u8string()),
                                       read_npy((d / "words" / "joint" / "joint_output.npy").u8string())};
                std::printf("%s (chunk %d, right %d frames, %zu steps, %zu vocabularies)\n",
                            d.lexically_relative(std::filesystem::u8path(args[2])).u8string().c_str(), window->chunk, window->right, steps.size(),
                            vocabularies.size());
                cases += vocabularies.size();
                bool counted = dumped_steps.shape[0] == (int64_t) steps.size();
                for (const Case & c : vocabularies) counted = counted && c.want.size() == steps.size();
                if (!counted) {
                    std::printf("  Haas-ASR's steps are not the %zu this stream takes\n", steps.size());
                    ok = false;
                    continue;
                }
                // Where each step's frames start among the dump's encoder output.
                std::vector<size_t> first_frame{0};
                for (size_t k = 0; k < steps.size(); k++) first_frame.push_back(first_frame.back() + (size_t) dumped_steps.i32[k * 5 + 4]);

                // The decodings and the guard from the dump's encoder output, projected once.
                const Npy encoded = read_npy((d / "words" / "encoded.npy").u8string());
                if (encoded.shape[0] != (int64_t) first_frame.back()) throw std::runtime_error(d.u8string() + "/words/encoded.npy holds other frames than the steps decode");
                Graph e;
                ggml_tensor * projected = recognizer.joint().project_encoder(e.ctx(), e.input(encoded.f32, encoded.shape[1], encoded.shape[0]));
                e.output(projected);
                e.compute(backend, allocr);
                const std::vector<float> rows = Graph::read(projected);
                for (const Case & c : vocabularies) {
                    const BoostingTree tree = words->tree(c.vocabulary);
                    const Boost boost{tree, c.vocabulary.alpha()};
                    std::printf(" %s\n", c.dir.filename().u8string().c_str());
                    for (const DecodeOn on : places) {
                        std::unique_ptr<DecodingStream> plain = recognizer.start_decoding(name, on, mode);
                        std::unique_ptr<DecodingStream> boosted = recognizer.start_decoding(name, on, mode, &boost);
                        StreamGuard settled(c.vocabulary, c.guard);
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
                            found.step(k, c.want[k], p, b, speech, text);
                        }
                        const bool texts = settled.text() == c.want_text;
                        found.print("from the dump's encoder output, decoded on the " + place_name(on) + ", text " + (texts ? "equal" : "DIFFERS"), c.want);
                        const Judged jp = judge(recognizer, on, rows, joints, c.plain, plain->decoding(), nullptr, "plain");
                        const Judged jb = judge(recognizer, on, rows, joints, c.boosted, boosted->decoding(), &boost, "boosted");
                        const bool pass = verdict(found, texts, jp, jb);
                        taken += pass && !(jp.same && jb.same);
                        ok = ok && pass;
                    }
                }

                // The whole stream from the audio, encoded once and decoded with every vocabulary in every place.
                std::vector<std::unique_ptr<WordsDecoding>> decodings;
                std::vector<Departures> found;
                for (const Case & c : vocabularies) {
                    for (const DecodeOn on : places) {
                        decodings.push_back(std::make_unique<WordsDecoding>(recognizer, name, mode, on, c.vocabulary, c.guard));
                        found.emplace_back();
                    }
                }
                std::vector<float> heard_rows;
                std::unique_ptr<Stream::Encoding> encoding =
                    Stream::encode(recognizer, *window, voiceprint,
                                   Stream::Sink{[&](size_t through) {
                                                    for (auto & w : decodings) w->step(through);
                                                    return true;
                                                },
                                                [&](const std::vector<float> & step_rows) {
                                                    heard_rows.insert(heard_rows.end(), step_rows.begin(), step_rows.end());
                                                    for (auto & w : decodings) w->rows(step_rows);
                                                }});
                size_t pushed = 0;
                for (size_t k = 0; k < steps.size(); k++) {
                    // A step before the last is computed once a sample past its buffer has arrived; the last at the end.
                    const size_t through = steps[k].last ? audio.size() : steps[k].start + steps[k].size + 1;
                    for (auto & w : decodings) w->hear(audio.data() + pushed, through - pushed);
                    encoding->push(audio.data() + pushed, through - pushed);
                    pushed = through;
                    for (auto & w : decodings) w->settle();
                    if (steps[k].last) {
                        encoding->end();
                        for (auto & w : decodings) w->end();
                    }
                    for (size_t i = 0; i < decodings.size(); i++) {
                        const WordsDecoding & w = *decodings[i];
                        found[i].step(k, vocabularies[i / places.size()].want[k], w.plain_text(), w.boosted_text(), w.speech(), w.text());
                    }
                }
                for (size_t i = 0; i < decodings.size(); i++) {
                    const Case & c = vocabularies[i / places.size()];
                    const DecodeOn on = places[i % places.size()];
                    const WordsDecoding & w = *decodings[i];
                    const bool texts = w.text() == c.want_text;
                    std::printf(" %s\n", c.dir.filename().u8string().c_str());
                    found[i].print("from the audio, decoded on the " + place_name(on) + ", text " + (texts ? "equal" : "DIFFERS"), c.want);
                    if (!texts) std::printf("    got  %s\n    want %s\n", w.text().c_str(), c.want_text.c_str());
                    const BoostingTree tree = words->tree(c.vocabulary);
                    const Boost boost{tree, c.vocabulary.alpha()};
                    const Judged jp = judge(recognizer, on, heard_rows, joints, c.plain, w.plain(), nullptr, "plain");
                    const Judged jb = judge(recognizer, on, heard_rows, joints, c.boosted, w.boosted(), &boost, "boosted");
                    const bool pass = verdict(found[i], texts, jp, jb);
                    taken += pass && !(jp.same && jb.same);
                    ok = ok && pass;
                }
            }
            ggml_gallocr_free(allocr);
        }
        ggml_backend_free(backend);
        std::printf("%zu vocabularies of streams, %zu decoded streams taken at a near tie: %s\n", cases, taken, ok ? "pass" : "FAIL");
        return ok ? 0 : 1;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
