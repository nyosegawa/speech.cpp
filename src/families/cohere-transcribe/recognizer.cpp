#include "recognizer.h"

#include <memory>
#include <utility>

#include "error.h"
#include "layout.h"

namespace cohere_transcribe {

Recognizer::Recognizer(const std::string & path, ggml_backend_t backend)
    : model_(path, backend, layout),
      backend_(backend),
      frontend_(model_),
      encoder_(model_),
      decoder_(model_, backend),
      text_(model_),
      splitter_(model_),
      languages_(model_.str_array("general.languages")),
      modes_(model_.str_array("cohere-transcribe.prompt.mode_names")),
      prefix_(model_.i32_array("cohere-transcribe.prompt.prefix_ids")),
      mode_ids_(model_.i32_array("cohere-transcribe.prompt.mode_ids")),
      language_ids_(model_.i32_array("cohere-transcribe.prompt.language_ids")),
      auto_language_(model_.i32("cohere-transcribe.prompt.auto_language_id")) {}

std::vector<int32_t> Recognizer::prompt(const RecognitionRequest & request) const {
    // The chat template's '<|startofcontext|><|startoftranscript|><|pnc|>', the mode's token and the language's, after
    // the decoder start token.
    std::vector<int32_t> ids = prefix_;
    ids.push_back(mode_ids_.at(request.mode));
    ids.push_back(request.language ? language_ids_.at(*request.language) : auto_language_);
    return ids;
}

std::vector<float> Recognizer::encode(const std::vector<float> & chunk, int64_t & frames) {
    const std::vector<float> features = frontend_.features(chunk);
    const int64_t feature_frames = (int64_t) features.size() / frontend_.mels();
    std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)> allocator(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend_)),
                                                                          ggml_gallocr_free);
    if (!allocator) throw Error(Fault::OutOfMemory, "cannot create the encoder's allocator");
    Graph g;
    ggml_tensor * out = encoder_.build(g, features, feature_frames);
    g.output(out);
    g.compute(backend_, allocator.get());
    frames = out->ne[1];
    return Graph::read(out);
}

Recognition Recognizer::recognize(const std::vector<float> & samples, const RecognitionRequest & request,
                                  const std::function<bool(double)> & progress, std::vector<ChunkReport> * chunks) {
    const std::vector<int64_t> bounds = splitter_.bounds(samples);
    const size_t n = bounds.size() - 1;
    const std::vector<int32_t> ids = prompt(request);
    const double steps = (double) decoder_.max_new_tokens(ids.size());
    std::vector<std::string> texts;
    Recognition out;
    for (size_t k = 0; k < n; k++) {
        const std::vector<float> chunk(samples.begin() + (std::ptrdiff_t) bounds[k], samples.begin() + (std::ptrdiff_t) bounds[k + 1]);
        int64_t frames = 0;
        const std::vector<float> bridged = encode(chunk, frames);
        if (!progress((k + 1.0 / 3) / n)) return {};
        bool stopped = false;
        const Generation gen = decoder_.generate(bridged, frames, ids, [&](size_t written) {
            stopped = !progress((k + 1.0 / 3 + 2.0 / 3 * (double) written / steps) / n);
            return !stopped;
        });
        if (stopped) return {};
        texts.push_back(text_.decode(gen.ids));
        out.limited = out.limited || gen.limited;
        if (chunks) chunks->push_back({bounds[k], bounds[k + 1], ids, gen.ids, texts.back(), gen.limited});
    }
    out.text = text_.join(texts, request.language ? std::optional<std::string>(languages_[*request.language]) : std::nullopt);
    return out;
}

}  // namespace cohere_transcribe
