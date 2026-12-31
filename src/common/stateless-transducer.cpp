#include "stateless-transducer.h"

#include <algorithm>
#include <stdexcept>

#include "error.h"

StatelessTransducer::StatelessTransducer(const ModelFile & m, const std::string & prefix)
    : m_(m),
      blank_((int) m.u32(prefix + "decoder.blank_id")),
      vocab_((int) m.tensor("joint.out.weight")->ne[1]),
      width_((int) m.tensor("dec.proj.weight")->ne[0]),
      groups_((int) m.u32(prefix + "decoder.groups")) {
    const std::vector<int32_t> context = m.i32_array(prefix + "decoder.initial_context");
    if (context.size() != initial_.size()) throw std::logic_error("a stateless decoder hears two tokens");
    std::copy(context.begin(), context.end(), initial_.begin());
}

bool StatelessTransducer::quantized(const ModelFile & m) {
    return ggml_is_quantized(m.stored_type("dec.proj.weight")) && ggml_is_quantized(m.stored_type("joint.out.weight"));
}

bool StatelessTransducer::reads(const std::string & name) {
    return name.rfind("dec.", 0) == 0 || name.rfind("joint.", 0) == 0;
}

ggml_tensor * StatelessTransducer::decoder(Graph & g, const std::vector<StatelessContext> & contexts) const {
    ggml_context * ctx = g.ctx();
    const int64_t n = (int64_t) contexts.size(), taps = (int64_t) initial_.size(), per_group = width_ / groups_;
    std::vector<int32_t> ids;
    std::vector<float> heard;
    for (const StatelessContext & c : contexts) {
        for (int32_t token : c) {
            ids.push_back(std::max(token, 0));
            heard.push_back(token >= 0 ? 1.0f : 0.0f);
        }
    }
    // The embeddings [width, taps * n], none's zero. Channel c of group g is row g * per_group + c, so they are
    // [per_group, groups, taps, n]; each group's inputs are [taps, per_group] with the tap fastest, as the kernel
    // [taps, per_group (in), width (out)] holds each output's taps, and a group's outputs are its kernel [taps *
    // per_group, per_group] times its inputs, which a product batched over the groups computes for every context.
    ggml_tensor * e = ggml_get_rows(ctx, m_.tensor("dec.embd"), g.input(ids, taps * n));
    e = ggml_mul(ctx, e, g.input(heard, 1, taps * n));
    e = ggml_reshape_4d(ctx, e, per_group, groups_, taps, n);
    e = ggml_reshape_3d(ctx, ggml_cont(ctx, ggml_permute(ctx, e, 1, 3, 0, 2)), taps * per_group, n, groups_);
    ggml_tensor * w = ggml_reshape_3d(ctx, m_.tensor("dec.conv.weight"), taps * per_group, per_group, groups_);
    ggml_tensor * y = mul_mat(ctx, w, e);
    y = ggml_reshape_2d(ctx, ggml_cont(ctx, ggml_permute(ctx, y, 0, 2, 1, 3)), width_, n);
    y = ggml_relu(ctx, y);
    return ggml_add(ctx, mul_mat(ctx, m_.tensor("dec.proj.weight"), y), m_.tensor("dec.proj.bias"));
}

ggml_tensor * StatelessTransducer::joiner(ggml_context * ctx, ggml_tensor * frames, ggml_tensor * decoded) const {
    // ggml_add() repeats its second operand, whichever of the two holds one column.
    ggml_tensor * h = ggml_tanh(ctx, frames->ne[1] >= decoded->ne[1] ? ggml_add(ctx, frames, decoded) : ggml_add(ctx, decoded, frames));
    return ggml_add(ctx, mul_mat(ctx, m_.tensor("joint.out.weight"), h), m_.tensor("joint.out.bias"));
}

StatelessSteps::StatelessSteps(const StatelessTransducer & transducer, ggml_backend_t backend)
    : t_(transducer), backend_(backend), allocr_(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend))) {
    if (!allocr_) throw Error(Fault::OutOfMemory, "cannot create the decoding's graph allocator");
}

StatelessSteps::~StatelessSteps() {
    ggml_gallocr_free(allocr_);
}

void StatelessSteps::compute(Graph & g, Heard & heard) {
    g.compute(backend_, allocr_);
    heard.graphs++;
}

namespace {

/** The contexts a decoding keeps the outputs of, a kilobyte or two each. */
constexpr size_t kMostContexts = 4096;

/**
 * The frames of the first run after a token, and the longest run. Each graph costs a round trip to the device, and each
 * frame of a run past the token it finds an evaluation of the joiner for nothing.
 */
constexpr int64_t kFirstRun = 8;
constexpr int64_t kLongestRun = 64;

int first_argmax(const float * v, int n) {
    int best = 0;
    for (int i = 1; i < n; i++) {
        if (v[i] > v[best]) best = i;
    }
    return best;
}

}  // namespace

std::vector<float> StatelessSteps::decoded(Heard & heard, const std::vector<StatelessContext> & contexts) {
    std::vector<StatelessContext> fresh;
    for (const StatelessContext & c : contexts) {
        if (!heard.outputs.count(c) && std::find(fresh.begin(), fresh.end(), c) == fresh.end()) fresh.push_back(c);
    }
    const size_t w = (size_t) t_.width();
    if (!fresh.empty()) {
        if (heard.outputs.size() + fresh.size() > kMostContexts) {
            std::map<StatelessContext, std::vector<float>> kept;
            for (const StatelessContext & c : contexts) {
                const auto at = heard.outputs.find(c);
                if (at != heard.outputs.end()) kept.emplace(c, at->second);
            }
            heard.outputs = std::move(kept);
        }
        Graph g;
        ggml_tensor * out = t_.decoder(g, fresh);
        g.output(out);
        compute(g, heard);
        const std::vector<float> values = Graph::read(out);
        for (size_t i = 0; i < fresh.size(); i++) {
            heard.outputs[fresh[i]].assign(values.begin() + (ptrdiff_t) (i * w), values.begin() + (ptrdiff_t) ((i + 1) * w));
        }
    }
    std::vector<float> rows;
    rows.reserve(contexts.size() * w);
    for (const StatelessContext & c : contexts) {
        const std::vector<float> & row = heard.outputs.at(c);
        rows.insert(rows.end(), row.begin(), row.end());
    }
    return rows;
}

StatelessSteps::Greedy StatelessSteps::start_greedy() const {
    Greedy greedy;
    greedy.context = t_.initial_context();
    return greedy;
}

void StatelessSteps::advance(Greedy & greedy, const std::vector<float> & encoded, float blank_penalty, const DecodingProgress & progress) {
    const int64_t w = t_.width(), frames = (int64_t) (encoded.size() / (size_t) w);
    const int vocab = t_.vocab(), blank = t_.blank();
    int64_t t = 0, run = kFirstRun;
    while (t < frames) {
        if (progress && !progress((double) t / (double) frames)) break;
        const int64_t n = std::min(run, frames - t);
        const std::vector<float> decoded = this->decoded(greedy.heard, {greedy.context});
        Graph g;
        ggml_tensor * f = g.input(std::vector<float>(encoded.begin() + (ptrdiff_t) (t * w), encoded.begin() + (ptrdiff_t) ((t + n) * w)), w, n);
        ggml_tensor * out = t_.joiner(g.ctx(), f, g.input(decoded, w, 1));
        g.output(out);
        compute(g, greedy.heard);
        std::vector<float> logits = Graph::read(out);
        int64_t found = 0;
        int token = blank;
        for (; found < n; found++) {
            float * row = &logits[(size_t) (found * vocab)];
            row[blank] -= blank_penalty;
            token = first_argmax(row, vocab);
            if (token != blank) break;
        }
        if (token == blank) {
            t += n;
            run = std::min(2 * run, kLongestRun);
            continue;
        }
        greedy.tokens.ids.push_back(token);
        greedy.tokens.frames.push_back(greedy.passed + t + found);
        greedy.context = {greedy.context[1], token};
        t += found + 1;
        run = kFirstRun;
    }
    greedy.passed += frames;
}

StatelessPlaces::OnCpu::OnCpu(const ModelFile & device, const std::string & prefix, int threads)
    : backend(start_device(find_device("cpu"), threads), ggml_backend_free),
      model(device, backend.get(), StatelessTransducer::reads),
      transducer(model, prefix),
      steps(transducer, backend.get()) {
    pool = CpuThreadpool(backend.get(), threads, "the decoding");
}

StatelessPlaces::StatelessPlaces(const ModelFile & m, const std::string & prefix, ggml_backend_t backend, int threads)
    : m_(m), prefix_(prefix), threads_(threads), on_cpu_(is_cpu_backend(backend)), transducer_(m, prefix), steps_(transducer_, backend) {}

StatelessSteps & StatelessPlaces::on(DecodeOn place) {
    if (place == DecodeOn::Device || on_cpu_) return steps_;
    if (!cpu_) cpu_ = std::make_unique<OnCpu>(m_, prefix_, threads_);
    return cpu_->steps;
}
