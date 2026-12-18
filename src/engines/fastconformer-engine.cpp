#include <algorithm>
#include <cmath>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "engine.h"
#include "error.h"
#include "fastconformer/recognizer.h"
#include "fastconformer/speaker.h"
#include "fastconformer/voice-file.h"

namespace {

class FastConformerEngine : public Engine {
public:
    FastConformerEngine(const std::string & path, ggml_backend_t backend, int threads) : backend_(backend), recognizer_(path, backend, threads) {
        if (recognizer_.encoder().focus()) speaker_ = std::make_unique<fastconformer::Speaker>(recognizer_.model(), backend);
    }

    /**
     * The three stages report their progress in thirds, the decoding by the frames it has passed: the frontend takes
     * milliseconds, the encoder runs as one graph, and the decoding steps frame by frame. A buffered stream computes
     * the frontend and the encoder of each step together, and reports the steps it has passed in the first two thirds.
     */
    Recognized transcribe(const std::vector<float> & samples, const RequestValues & values, Run & run) override {
        // Before the work passes anything to the caller, so that a request whose keywords are refused can be fixed and run.
        const std::optional<fastconformer::Vocabulary> vocabulary = vocabulary_of(values);
        const std::optional<fastconformer::Streaming> streaming = streaming_of(values);
        const std::vector<float> & voiceprint = values.has(SPEECH_OPT_VOICE) ? voices_.at(values.string(SPEECH_OPT_VOICE)) : kNoVoiceprint;
        const std::optional<fastconformer::Window> window = window_of(values);
        if (window && vocabulary) {
            throw Error(Fault::Unsupported,
                        "the option keywords applies only to a recognition of the whole audio, not a stream with chunk_size_ms; leave out "
                        "keywords or chunk_size_ms",
                        speech_option_name(SPEECH_OPT_KEYWORDS));
        }
        std::vector<float> projected;
        if (window) {
            // A buffered stream computes the features of each step's buffer with its encoder, together two thirds.
            projected = recognizer_.encode_buffered(samples, *window, voiceprint, [&](double done) { return run.progress(done * 2 / 3); });
            if (run.stopped()) return {};
        } else {
            int64_t frames = 0;
            const std::vector<float> features = recognizer_.features(samples, frames);
            if (!run.progress(1.0 / 3)) return {};
            projected = streaming ? recognizer_.encode(features, frames, *streaming) : recognizer_.encode(features, frames, voiceprint);
            if (!run.progress(2.0 / 3)) return {};
        }
        const std::string & name = values.has(SPEECH_OPT_DECODING) ? values.string(SPEECH_OPT_DECODING) : recognizer_.decodings().front();
        const int mode = recognizer_.modes().empty() ? 0 : recognizer_.mode(values.string(SPEECH_OPT_TRANSCRIPT_MODE));
        const fastconformer::DecodeOn on = recognizer_.transducer() && values.boolean(SPEECH_OPT_DECODE_ON_CPU) ? fastconformer::DecodeOn::Cpu
                                                                                                                : fastconformer::DecodeOn::Device;
        const auto progress = [&](double done) { return run.progress((2 + done) / 3); };
        if (vocabulary) return with_keywords(*vocabulary, values, samples, projected, name, mode, on, progress, run);
        const fastconformer::Decoding found = recognizer_.decoding(projected, name, on, progress, mode);
        if (run.stopped()) return {};
        const fastconformer::Detokenizer & detokenizer = recognizer_.detokenizer();
        Recognized out;
        out.text = recognizer_.text(found);
        out.languages = recognizer_.languages(found);
        const fastconformer::Decoding decoding = recognizer_.without_tags(found);
        if (values.boolean(SPEECH_OPT_TIMESTAMPS)) {
            const std::vector<std::string> texts = recognizer_.token_texts(found);
            const std::vector<fastconformer::Span> spans = fastconformer::token_spans(decoding, detokenizer);
            for (size_t i = 0; i < texts.size(); i++) {
                out.tokens.push_back({recognizer_.audio_seconds(spans[i].start, samples.size()), recognizer_.audio_seconds(spans[i].end, samples.size()), texts[i]});
            }
            for (const fastconformer::Segment & s : recognizer_.segments(found)) {
                out.segments.push_back({recognizer_.audio_seconds(s.span.start, samples.size()), recognizer_.audio_seconds(s.span.end, samples.size()), s.text});
            }
        }
        run.progress(1);
        return out;
    }

    void warm_up() override {
        // The first recognition builds Metal's pipelines and compiles Vulkan's shaders, which take seconds, for the
        // encoder and for a decoding on the device, which a request can ask for. Where requests decode on the CPU by
        // default, a decoding there makes the CPU's copy of the decoding's tensors, which a model on a GPU makes when a
        // decoding first computes on the CPU.
        const std::vector<float> second((size_t) recognizer_.sample_rate(), 0.0f);
        int64_t frames = 0;
        const std::vector<float> features = recognizer_.features(second, frames);
        const std::vector<float> projected = recognizer_.streaming() ? recognizer_.encode(features, frames, recognizer_.default_streaming())
                                                                      : recognizer_.encode(features, frames);
        recognizer_.decoding(projected, recognizer_.decodings().front(), fastconformer::DecodeOn::Device);
        if (recognizer_.transducer() && fastconformer::quantized_decoding(recognizer_.model())) {
            recognizer_.decoding(projected, recognizer_.decodings().front(), fastconformer::DecodeOn::Cpu);
        }
    }

    bool computes_on_cpu() const override { return true; }

    std::string add_voice(const std::string & name, const std::string & path) override {
        voices_.emplace(name, fastconformer::load_voiceprint(recognizer_.model(), *speaker_, backend_, path));
        return "";
    }

private:
    /** The voiceprint of a request without a voice, which follows no speaker. */
    inline static const std::vector<float> kNoVoiceprint;

    /**
     * A streaming model's chunk and prompt for the request, or none for another model: the chunk of chunk_size_ms, one
     * the file holds, in encoder frames, and the prompt of its language.
     */
    std::optional<fastconformer::Streaming> streaming_of(const RequestValues & values) const {
        if (!recognizer_.streaming()) return std::nullopt;
        const ModelFile & m = recognizer_.model();
        const int64_t ms = values.integer(SPEECH_OPT_CHUNK_SIZE_MS), frame = recognizer_.frame_ms();
        const std::vector<int32_t> chunks = m.i32_array("fastconformer.streaming.chunk_frames");
        if (ms % frame != 0 || std::find(chunks.begin(), chunks.end(), (int32_t) (ms / frame)) == chunks.end()) {
            std::string sizes;
            for (int32_t c : chunks) sizes += (sizes.empty() ? "" : ", ") + std::to_string(c * frame);
            throw Error(Fault::OutOfRange, "the model streams in chunks of " + sizes + " ms, not " + std::to_string(ms) + " ms; give one of them",
                        speech_option_name(SPEECH_OPT_CHUNK_SIZE_MS));
        }
        const std::string language = values.has(SPEECH_OPT_LANGUAGE) ? values.string(SPEECH_OPT_LANGUAGE) : std::string("auto");
        return fastconformer::Streaming{(int) (ms / frame), recognizer_.prompt(language)};
    }

    /**
     * The window of a request that streams a model trained to stream as well, one that sets chunk_size_ms, in encoder
     * frames: the chunk of chunk_size_ms, one of fastconformer.unified.chunks, the right context of right_context_ms,
     * and the file's left context; or none for a request without chunk_size_ms, which takes no right_context_ms, and
     * for another model. right_context_ms is a whole number of frames within the range the table holds.
     */
    std::optional<fastconformer::Window> window_of(const RequestValues & values) const {
        if (!recognizer_.buffered()) return std::nullopt;
        const ModelFile & m = recognizer_.model();
        if (!values.has(SPEECH_OPT_CHUNK_SIZE_MS)) {
            if (values.given(SPEECH_OPT_RIGHT_CONTEXT_MS)) {
                throw Error(Fault::InvalidArgument, "the option right_context_ms applies only to a stream; leave it out or give chunk_size_ms",
                            speech_option_name(SPEECH_OPT_RIGHT_CONTEXT_MS));
            }
            return std::nullopt;
        }
        const int64_t chunk = values.integer(SPEECH_OPT_CHUNK_SIZE_MS), right = values.integer(SPEECH_OPT_RIGHT_CONTEXT_MS), frame = recognizer_.frame_ms();
        const std::vector<int32_t> chunks = m.i32_array("fastconformer.unified.chunks");
        if (chunk % frame != 0 || std::find(chunks.begin(), chunks.end(), (int32_t) (chunk / frame)) == chunks.end()) {
            std::string sizes;
            for (int32_t c : chunks) sizes += (sizes.empty() ? "" : ", ") + std::to_string(c * frame);
            throw Error(Fault::OutOfRange, "the model streams in chunks of " + sizes + " ms, not " + std::to_string(chunk) + " ms; give one of them",
                        speech_option_name(SPEECH_OPT_CHUNK_SIZE_MS));
        }
        if (right % frame != 0) {
            throw Error(Fault::OutOfRange,
                        "the right context is a whole number of the model's " + std::to_string(frame) + " ms frames, not " + std::to_string(right) +
                            " ms; give a multiple of " + std::to_string(frame),
                        speech_option_name(SPEECH_OPT_RIGHT_CONTEXT_MS));
        }
        return fastconformer::Window{(int) m.u32("fastconformer.unified.left"), (int) (chunk / frame), (int) (right / frame)};
    }

    /**
     * The vocabulary of the request's keywords, or none for a request without keywords, which takes no keywords_alpha or
     * keywords_guard. A request with keywords takes no timestamps, since the keywords write the text after the decoding,
     * so that no decoding's tokens make it. Keywords of blank lines alone are refused rather than read as none, so that a
     * request has keywords exactly where their value is not "", which a caller tells without the rules of whitespace.
     */
    std::optional<fastconformer::Vocabulary> vocabulary_of(const RequestValues & values) const {
        const std::string given = values.has(SPEECH_OPT_KEYWORDS) ? values.string(SPEECH_OPT_KEYWORDS) : std::string();
        const std::vector<std::string> keywords = fastconformer::word_entries(given);
        if (keywords.empty() && !given.empty()) {
            throw Error(Fault::InvalidArgument, "the option keywords holds blank lines alone; give a keyword on a line, or \"\" for none",
                        speech_option_name(SPEECH_OPT_KEYWORDS));
        }
        if (keywords.empty()) {
            for (speech_option unused : {SPEECH_OPT_KEYWORDS_ALPHA, SPEECH_OPT_KEYWORDS_GUARD}) {
                if (values.given(unused)) {
                    throw Error(Fault::InvalidArgument,
                                std::string("the option ") + speech_option_name(unused) + " applies only with keywords; leave it out or give keywords",
                                speech_option_name(unused));
                }
            }
            return std::nullopt;
        }
        if (values.boolean(SPEECH_OPT_TIMESTAMPS)) {
            throw Error(Fault::InvalidArgument,
                        "the option timestamps applies only without keywords, which write the text after the decoding, so that no tokens "
                        "carry its times; leave out timestamps or keywords",
                        speech_option_name(SPEECH_OPT_TIMESTAMPS));
        }
        const std::optional<float> alpha =
            values.has(SPEECH_OPT_KEYWORDS_ALPHA) ? std::optional<float>((float) values.number(SPEECH_OPT_KEYWORDS_ALPHA)) : std::nullopt;
        return naming(speech_option_name(SPEECH_OPT_KEYWORDS),
                      [&] { return fastconformer::Vocabulary(keywords, alpha, recognizer_.words()->default_alpha()); });
    }

    /** A recognition with the custom vocabulary of the request's keywords, in the transcript mode `mode`: its text alone. */
    Recognized with_keywords(const fastconformer::Vocabulary & vocabulary, const RequestValues & values, const std::vector<float> & samples,
                             const std::vector<float> & projected, const std::string & name, int mode, fastconformer::DecodeOn on,
                             const fastconformer::DecodingProgress & progress, Run & run) {
        const fastconformer::WordsText found = recognizer_.words()->recognize(recognizer_, vocabulary, values.boolean(SPEECH_OPT_KEYWORDS_GUARD),
                                                                              samples, projected, name, on, progress, mode);
        if (run.stopped()) return {};
        Recognized out;
        out.text = found.text;
        run.progress(1);
        return out;
    }

    ggml_backend_t backend_;
    fastconformer::Recognizer recognizer_;
    /** The speaker network of a model with focus mode, which makes the voiceprint of a WAVE file added as a voice. */
    std::unique_ptr<fastconformer::Speaker> speaker_;
    /** The voiceprint of each voice added, by its name. */
    std::map<std::string, std::vector<float>> voices_;
};

}  // namespace

/**
 * The table of the options FastConformer takes. The model has no input for a language, so a request's language is
 * checked against the model's and not used; parakeet-tdt-0.6b-v3 finds the language of the audio itself. A model with
 * more than one decoding, an RNN-T's beam search and greedy decoding, takes the decoding, the one NeMo's transcribe()
 * runs by default being the default; TDT's one decoding is no choice. Every transducer takes where its decoding
 * computes, which a model on the CPU takes too, so that a request does not depend on the device the model was loaded
 * on. It decodes on the CPU by default where the decoding's matrices are quantized, whose step the CPU computes in less
 * time than a GPU's round trip, and on the GPU where they are F16 or F32: on an i9-9900K with 4 threads, a step of
 * parakeet-tdt-0.6b-v3 took 228 us in Q8_0 and 562 us in F16, where a graph's round trip on Vulkan takes 0.6 to 0.7 ms
 * and Metal's 0.3 ms (2026-10-13). A CTC model's decoding takes the argmax of the logits of the encoder's graph on the
 * host, wherever the model is, so that it takes no such option. A model with transcript modes (Haas-ja-v1.5) takes the
 * mode, its default the first, which Haas-ASR's ModeTransducerModel takes when a call names none. A model with a
 * speaker network (Haas-ja-v1.5) takes voice files, the voiceprints of speakers made from their recordings, which bind
 * to its speaker network's SHA-256, and a request's voice, which it follows in focus mode; a request without one
 * follows no speaker, as Haas-ASR's transcribe() does without a voiceprint. A model trained to stream as well
 * (Haas-ja-v1.5) takes chunk_size_ms, which streams the request where it is set, and right_context_ms, its default the
 * file's.
 */
FamilyInfo describe_fastconformer(const std::shared_ptr<const ModelFile> & file) {
    FamilyInfo info;
    const bool prompted = !file->str_array("fastconformer.prompt.locales").empty();
    if (file->str("fastconformer.speaker.network") != "none") {
        info.voice_codec = file->str("fastconformer.speaker.sha256");
        info.voice_recordings = true;
        info.options.push_back({SPEECH_OPT_VOICE, false, true});
    }
    info.options.push_back({SPEECH_OPT_LANGUAGE, false, prompted, std::string("auto")});
    info.options.push_back({SPEECH_OPT_TIMESTAMPS, false, true, false});
    const std::vector<std::string> decodings = fastconformer::decodings(*file);
    if (decodings.size() > 1) {
        OptionSpec decoding{SPEECH_OPT_DECODING, false, true, decodings.front()};
        decoding.choices = decodings;
        info.options.push_back(decoding);
    }
    if (fastconformer::transducer(*file)) {
        info.options.push_back({SPEECH_OPT_DECODE_ON_CPU, false, true, fastconformer::quantized_decoding(*file)});
    }
    if (fastconformer::WordsModel::offers(*file)) {
        info.options.push_back({SPEECH_OPT_KEYWORDS, false, true, std::string()});
        // Haas-ASR's alpha where a request gives none depends on the number of words its keywords make, so the option
        // has no default of its own, as spkcache_len has none apart from the streaming mode.
        info.options.push_back({SPEECH_OPT_KEYWORDS_ALPHA, false, true, std::nullopt, 0, INFINITY, true});
        info.options.push_back({SPEECH_OPT_KEYWORDS_GUARD, false, true, true});
    } else if (file->layout_version() < 4 && file->str("general.name") == "Haas-ja-v1.0") {
        // Haas-ASR's vocabulary came with layout 4, the first whose files hold its settings.
        info.lacks.push_back({SPEECH_OPT_KEYWORDS, "",
                              file->path() + " has layout " + std::to_string(file->layout_version()) +
                                  ", which lacks the settings of Haas-ASR's custom vocabulary that keywords needs; " + file->remedy()});
    }
    // The milliseconds of an encoder frame: the hop length times the subsampling factor, at the model's rate.
    const int64_t frame = (int64_t) file->u32("fastconformer.frontend.hop_length") * file->u32("fastconformer.encoder.subsampling_factor") *
                          1000 / file->u32("speech.sample_rate");
    const std::vector<int32_t> unified = file->i32_array("fastconformer.unified.chunks");
    if (!unified.empty()) {
        // A model trained to stream as well recognizes the whole audio at once unless a request streams it with a chunk,
        // so that the option has no default.
        const auto [least, most] = std::minmax_element(unified.begin(), unified.end());
        info.options.push_back({SPEECH_OPT_CHUNK_SIZE_MS, false, true, std::nullopt, (double) (*least * frame), (double) (*most * frame)});
    }
    if (file->str("fastconformer.encoder.attention") == "rel_pos_chunked") {
        const std::vector<int32_t> chunks = file->i32_array("fastconformer.streaming.chunk_frames");
        const auto [least, most] = std::minmax_element(chunks.begin(), chunks.end());
        info.options.push_back({SPEECH_OPT_CHUNK_SIZE_MS, false, true, (int64_t) (file->u32("fastconformer.streaming.default_chunk_frames") * frame),
                                (double) (*least * frame), (double) (*most * frame)});
    }
    const std::vector<std::string> modes = file->str_array("fastconformer.decoder.modes");
    if (!modes.empty()) {
        OptionSpec mode{SPEECH_OPT_TRANSCRIPT_MODE, false, true, modes.front()};
        mode.choices = modes;
        info.options.push_back(mode);
    }
    if (!unified.empty()) {
        const std::vector<int32_t> rights = file->i32_array("fastconformer.unified.rights");
        const auto [least, most] = std::minmax_element(rights.begin(), rights.end());
        info.options.push_back({SPEECH_OPT_RIGHT_CONTEXT_MS, false, true, (int64_t) (file->u32("fastconformer.unified.right") * frame),
                                (double) (*least * frame), (double) (*most * frame)});
    }
    return info;
}

std::unique_ptr<Engine> load_fastconformer(const std::string & path, ggml_backend_t backend, int threads) {
    return std::make_unique<FastConformerEngine>(path, backend, threads);
}

/** A voice file of one or more recordings of one speaker, each a WAVE file with no transcript, taken as recorded. */
void make_fastconformer_voice(const std::string & model_path, const VoiceRecipe & recipe, const std::string & voice_path, ggml_backend_t backend) {
    if (!recipe.embedding.empty() || !recipe.normalize || recipe.lufs) {
        throw Error(Fault::InvalidArgument, "a voiceprint is made of recordings as they are, without an embedding or a loudness; leave them out",
                    !recipe.embedding.empty() ? "embedding" : "loudness");
    }
    std::vector<std::string> paths;
    for (const VoicePart & part : recipe.parts) {
        if (part.voice_file || part.transcript || part.speaker) {
            throw Error(Fault::InvalidArgument,
                        "a voiceprint is made of WAVE files of one speaker alone, without voice files, transcripts or speakers; give recordings",
                        "references");
        }
        paths.push_back(part.path);
    }
    fastconformer::make_voice_file(model_path, paths, voice_path, backend);
}
