#include "stream.h"

#include "error.h"

namespace chibi_asr_v2 {

StreamEncoder::StreamEncoder(const Frontend & frontend, const Encoder & encoder, int tail_frames, ggml_backend_t backend, EncoderStages * stages)
    : frontend_(frontend),
      encoder_(encoder),
      tail_(tail_frames),
      backend_(backend),
      allocr_(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend))),
      cache_(encoder, backend) {
    if (!allocr_) throw Error(Fault::OutOfMemory, "cannot create a stream's graph allocator");
    chunk_ = encoder_.chunk(graph_, cache_, stages);
    if (stages) {
        graph_.output(stages->embed);
        for (ggml_tensor * stack : stages->stacks) graph_.output(stack);
        graph_.output(stages->out);
    }
    graph_.output(chunk_.out);
}

StreamEncoder::~StreamEncoder() {
    ggml_gallocr_free(allocr_);
}

void StreamEncoder::push(const float * samples, size_t n, const Sink & sink) {
    if (stopped_) return;
    samples_.insert(samples_.end(), samples, samples + n);
    const std::vector<float> features = frontend_.features(samples_);
    features_.insert(features_.end(), features.begin(), features.end());
    samples_.erase(samples_.begin(), samples_.begin() + (ptrdiff_t) (frontend_.frames(samples_.size()) * frontend_.hop()));
    compute(sink);
}

void StreamEncoder::end(const Sink & sink) {
    if (stopped_) return;
    const int64_t step = encoder_.chunk_step(), have = (int64_t) features_.size() / frontend_.mels();
    const int64_t chunks = (have + tail_ + step - 1) / step, want = chunks * step + encoder_.chunk_features() - step;
    for (int64_t f = have; f < want; f++) features_.insert(features_.end(), frontend_.silence().begin(), frontend_.silence().end());
    compute(sink);
}

void StreamEncoder::compute(const Sink & sink) {
    const size_t mels = (size_t) frontend_.mels(), read = (size_t) encoder_.chunk_features() * mels, step = (size_t) encoder_.chunk_step() * mels;
    size_t at = 0;
    for (; !stopped_ && at + read <= features_.size(); at += step) {
        encoder_.set(graph_, chunk_, std::vector<float>(features_.begin() + (ptrdiff_t) at, features_.begin() + (ptrdiff_t) (at + read)), chunks_);
        if (chunks_ == 0) graph_.compute(backend_, allocr_);
        else graph_.compute_again(backend_);
        chunks_++;
        stopped_ = !sink(Graph::read(chunk_.out));
    }
    features_.erase(features_.begin(), features_.begin() + (ptrdiff_t) at);
}

}  // namespace chibi_asr_v2
