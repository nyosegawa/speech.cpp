#include "recognizer.h"

#include <algorithm>
#include <stdexcept>

#include "error.h"
#include "graph.h"
#include "layout.h"
#include "sentence-segments.h"

namespace chibi_asr_v2 {

std::vector<Width> widths(const ModelFile & m) {
    const std::string p = "chibi-asr-v2.decoder.";
    const std::vector<int32_t> beams = m.i32_array(p + "beam_sizes");
    const std::vector<float> stream = m.f32_array(p + "blank_penalties_stream"), whole = m.f32_array(p + "blank_penalties_full");
    const std::vector<float> scores = m.f32_array(p + "word_scores");
    std::vector<Width> out;
    for (size_t i = 0; i < beams.size(); i++) out.push_back({beams[i], stream[i], whole[i], scores[i]});
    return out;
}

Recognizer::Recognizer(const std::string & path, ggml_backend_t backend, int threads)
    : backend_(backend),
      model_(path, backend, layout),
      frontend_(model_),
      encoder_(model_),
      places_(model_, "chibi-asr-v2.", backend, threads),
      splitter_(model_, "chibi-asr-v2."),
      widths_(widths(model_)),
      tokens_(model_.str_array("chibi-asr-v2.tokenizer.tokens")),
      filler_(tokens_.size(), false),
      tail_((int) model_.u32("chibi-asr-v2.decoder.tail_frames")),
      frame_ms_((int) model_.u32("chibi-asr-v2.decoder.frame_ms")),
      allocr_(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend))) {
    if (!allocr_) throw Error(Fault::OutOfMemory, "cannot create a graph allocator");
    for (int32_t id : model_.i32_array("chibi-asr-v2.tokenizer.fillers")) filler_[(size_t) id] = true;
}

Recognizer::~Recognizer() {
    ggml_gallocr_free(allocr_);
}

std::vector<float> Recognizer::encode(const std::vector<float> & samples) {
    std::vector<float> heard = samples;
    heard.resize(samples.size() + (size_t) (tail_ * frontend_.hop()), 0.0f);
    Graph g;
    ggml_tensor * out = encoder_.whole(g, frontend_.features(heard), frontend_.frames(heard.size()));
    g.output(out);
    g.compute(backend_, allocr_);
    return Graph::read(out);
}

Search Recognizer::search(Context context, const Request & request) {
    const auto width = std::find_if(widths_.begin(), widths_.end(), [&](const Width & w) { return w.beam == request.beam; });
    if (width == widths_.end()) throw std::logic_error("a request searches with a beam the file has no settings for");
    return Search(places_.on(request.on), {width->beam, context == Context::Stream ? width->penalty_stream : width->penalty_whole, request.words});
}

Recognition Recognizer::transcribe(const std::vector<float> & samples, const Request & request, const Progress & progress) {
    const std::vector<int64_t> bounds = splitter_.bounds(samples);
    const double total = (double) samples.size();
    Recognition out;
    for (size_t p = 0; p + 1 < bounds.size(); p++) {
        const std::vector<float> piece(samples.begin() + (ptrdiff_t) bounds[p], samples.begin() + (ptrdiff_t) bounds[p + 1]);
        const double first = (double) bounds[p] / total, share = (double) piece.size() / total;
        // The encoder takes half of a piece's share of the progress, its search the other half.
        if (progress && !progress(first)) break;
        const std::vector<float> encoded = encode(piece);
        bool stopped = false;
        Search search = this->search(Context::Whole, request);
        search.advance(encoded, [&](double done) { return !progress || !(stopped = !progress(first + share * (0.5 + done / 2))); });
        if (stopped) break;
        Recognition found = recognition(search.best(), request.fillers, (double) bounds[p] / sample_rate(), (double) bounds[p + 1] / sample_rate());
        out.text += found.text;
        out.token_texts.insert(out.token_texts.end(), found.token_texts.begin(), found.token_texts.end());
        out.starts.insert(out.starts.end(), found.starts.begin(), found.starts.end());
    }
    return out;
}

std::shared_ptr<const Words> Recognizer::words(const std::vector<std::string> & keywords, double score) const {
    std::vector<std::vector<int32_t>> tokens;
    for (const std::string & keyword : keywords) tokens.push_back(word_tokens(keyword, tokens_));
    return std::make_shared<Words>(tokens, score, places_.transducer().blank());
}

std::string Recognizer::text(const std::vector<int32_t> & ids, bool fillers) const {
    std::string text;
    for (int32_t id : ids) {
        if (fillers || !filler_[(size_t) id]) text += tokens_[(size_t) id];
    }
    return text;
}

Recognition Recognizer::recognition(const EmittedTokens & tokens, bool fillers, double first, double last) const {
    Recognition out;
    out.text = text(tokens.ids, fillers);
    for (size_t i = 0; i < tokens.ids.size(); i++) {
        const size_t id = (size_t) tokens.ids[i];
        if (!fillers && filler_[id]) continue;
        out.token_texts.push_back(tokens_[id]);
        out.starts.push_back(std::min(first + seconds(tokens.frames[i]), last));
    }
    return out;
}

std::vector<size_t> Recognizer::segment_ends(const std::vector<std::string> & texts) const {
    std::vector<bool> starts(texts.size(), false);
    if (!starts.empty()) starts[0] = true;
    return ::segment_ends(texts, starts, {}, model_.str_array("chibi-asr-v2.segment.breaks"));
}

Stream::Stream(Recognizer & recognizer, const Request & request, Reached reached)
    : recognizer_(recognizer),
      fillers_(request.fillers),
      reached_(std::move(reached)),
      encoder_(recognizer.frontend(), recognizer.encoder(), recognizer.tail_frames(), recognizer.backend()),
      search_(recognizer.search(Context::Stream, request)) {}

bool Stream::take(const std::vector<float> & rows) {
    search_.advance(rows);
    const std::vector<int32_t> & ids = search_.settled().ids;
    settled_ += recognizer_.text(std::vector<int32_t>(ids.begin() + (ptrdiff_t) settled_tokens_, ids.end()), fillers_);
    settled_tokens_ = ids.size();
    chunks_++;
    const size_t reached = chunks_ * (size_t) (recognizer_.encoder().chunk_step() * recognizer_.frontend().hop());
    return !reached_ || reached_(std::min(reached, samples_));
}

void Stream::push(const float * samples, size_t n) {
    samples_ += n;
    encoder_.push(samples, n, [&](const std::vector<float> & rows) { return take(rows); });
}

void Stream::end() {
    if (samples_ == 0) throw Error(Fault::OutOfRange, "the audio has no samples; the model needs at least one", "audio");
    encoder_.end([&](const std::vector<float> & rows) { return take(rows); });
}

Recognition Stream::recognition() const {
    return recognizer_.recognition(search_.best(), fillers_, 0, (double) samples_ / recognizer_.sample_rate());
}

}  // namespace chibi_asr_v2
