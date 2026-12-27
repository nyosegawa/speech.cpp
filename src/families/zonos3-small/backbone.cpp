#include "backbone.h"

#include <cmath>

#include "backend.h"
#include "error.h"
#include "mixers.h"

namespace zonos3 {
namespace {

using Tensor = ggml_tensor *;

}  // namespace

std::vector<TensorSpec> backbone_tensors(const ModelFile & m) {
    static const Storage f = float32_storage();
    static const Storage matrix = {{}, {{GGML_TYPE_F32, kFirstLayoutRelease}, {GGML_TYPE_Q8_0, kFirstLayoutRelease}}};
    static const Storage tables = {{}, {{GGML_TYPE_F32, kFirstLayoutRelease}, {GGML_TYPE_F16, kFirstLayoutRelease}}};
    static const Storage expert = {{}, {{GGML_TYPE_F32, kFirstLayoutRelease}, {GGML_TYPE_Q4_0, kFirstLayoutRelease}}};
    for (auto key : {"lm.period", "lm.eps", "lm.softcap"})
        if (!(std::isfinite(m.f32(key)) && m.f32(key) > 0))
            throw Error(Fault::File, m.path() + ": invalid " + key + "; " + m.remedy());
    std::vector<TensorSpec> specs = {{"queries", {2560, 97}, f}, {"out_norm", {2560}, f},
        {"emb.audio0", {2560, 4098}, tables}, {"emb.audio1", {2560, 4098}, tables}, {"emb.text", {2560, 41089}, tables},
        {"head.audio", {2560, 40980}, matrix}, {"head.text", {2560, 41088}, matrix}};
    for (int l = 0; l < layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        add_block(specs, p, {{"attn_norm", {2560}, f}, {"ffn_norm", {2560}, f}});
        if (l % 4 == 3)
            add_block(specs, p, {{"attn_in", {2560, 5152}, matrix}, {"temp_abs", {32}, f}, {"wo", {4096, 2560}, matrix}});
        else
            add_block(specs, p, {{"ssm_in_qkv", {2560, 6144}, matrix}, {"ssm_in_z", {2560, 3072}, matrix},
                {"ssm_in_a", {2560, 24}, matrix}, {"ssm_in_b", {2560, 24}, matrix}, {"ssm_conv1d", {4, 6144}, f},
                {"ssm_a_log", {24}, f}, {"ssm_dt_bias", {24}, f}, {"ssm_norm", {128}, f}, {"ssm_out", {3072, 2560}, matrix}});
        if (!l)
            add_block(specs, p, {{"up", {2560, 5120}, matrix}, {"gate", {2560, 5120}, matrix}, {"down", {5120, 2560}, matrix}});
        else
            add_block(specs, p, {{"router", {2560, 256}, f}, {"bias", {256}, f}, {"compress", {2560, 640}, matrix},
                {"expand", {640, 2560}, matrix}, {"up", {640, 2560, 256}, expert}, {"gate", {640, 2560, 256}, expert},
                {"down", {2560, 640, 256}, expert}});
    }
    return specs;
}

Backbone::Backbone(const ModelFile & m, ggml_backend_t backend, ggml_backend_t cpu, Head head)
    : m_(m), backend_(backend),
      recurrent_(backend_, 36, 128, 128, 24, 4, 6144),
      alloc_(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend_)), ggml_gallocr_free) {
    if (!alloc_) throw Error(Fault::OutOfMemory, "cannot allocate the ZONOS3-Small graph");
    if (cpu) {
        ggml_backend_t backends[] = {backend_, cpu};
        sched_.reset(ggml_backend_sched_new(backends, nullptr, 2, 32768, false, false));
        if (!sched_) throw Error(Fault::OutOfMemory, "cannot schedule the ZONOS3-Small layers");
    }
    if (!is_cpu_backend(backend_)) {
        // Reserve the last full block before a second model can take the memory it needs.
        start(16384);
        position_ = 16384 - prompt_block;
        Graph g;
        build(g, std::vector<Row>(prompt_block, Row{m_.size("text.pad")}), std::vector<float>(2560 * prompt_block), head);
        const bool ok = sched_ ? ggml_backend_sched_reserve(sched_.get(), g.cgraph()) : ggml_gallocr_reserve(alloc_.get(), g.cgraph());
        if (!ok) throw Error(Fault::OutOfMemory, "cannot reserve ZONOS3-Small graph buffers on " + std::string(ggml_backend_name(backend_)));
        position_ = 0;
    }
}

void Backbone::start(int capacity) {
    if (capacity < 1 || capacity > 16384)
        throw Error(Fault::OutOfRange, "give a ZONOS3-Small context of 1 to 16384 rows");
    if (!cache_ || cache_->capacity() < capacity) {
        cache_.reset();
        cache_ = std::make_unique<KeysValues>(backend_, 12, 128, 4, capacity);
    }
    position_ = 0;
    ggml_backend_buffer_clear(recurrent_.buffer, 0);
}

std::vector<float> Backbone::prompt(const Ids & ids, const std::vector<float> & features, Head head) {
    if (ids.empty()) throw Error(Fault::InvalidArgument, "empty ZONOS3-Small prompt");
    size_t offset = 0;
    std::vector<float> logits;
    const size_t block = is_cpu_backend(backend_) ? 512 : prompt_block;
    for (size_t first = 0; first < ids.size(); first += block) {
        std::vector<Row> rows;
        const auto start = offset;
        for (size_t i = first; i < std::min(ids.size(), first + block); ++i) {
            rows.push_back({ids[i]});
            if (ids[i] == m_.size("text.pad")) offset += 2560;
        }
        if (offset > features.size()) throw Error(Fault::File, "not enough context vectors for the ZONOS3-Small prompt");
        logits = run(rows, {features.begin() + start, features.begin() + offset}, head);
    }
    if (features.size() != offset) throw Error(Fault::File, "extra context vectors for the ZONOS3-Small prompt");
    return logits;
}

std::vector<float> Backbone::run(const std::vector<Row> & rows, const std::vector<float> & context, Head head) {
    if (!cache_ || rows.empty() || rows.size() > 512 || rows.size() > (size_t) (cache_->capacity() - position_))
        throw Error(Fault::OutOfRange, "give 1 to 512 ZONOS3-Small rows within the remaining context");
    Graph g;
    Tensor output = build(g, rows, context, head);
    if (sched_) g.compute(sched_.get());
    else g.compute(backend_, alloc_.get());
    position_ += (int) rows.size();
    return Graph::read(output);
}

Tensor Backbone::build(Graph & g, const std::vector<Row> & rows, const std::vector<float> & context, Head head) {
    const int n = (int) rows.size();
    Ids text, a, b, indices;
    int clips = 0;
    for (const auto & row : rows) {
        if (row.text < 0 || row.text > 41088 || row.first < 0 || row.first >= 4098 || row.second < 0 || row.second >= 4098)
            throw Error(Fault::InvalidArgument, "invalid ZONOS3-Small vocabulary id");
        const bool clip = row.text == 41088 && row.first == 4097 && row.second == 4097;
        indices.push_back(clip ? n + clips++ : (int) text.size());
        text.push_back(row.text);
        a.push_back(row.first);
        b.push_back(row.second);
    }
    if (context.size() != (size_t) clips * 2560)
        throw Error(Fault::InvalidArgument, "supply one projected vector per ZONOS3-Small context row", "audio");
    auto * c = g.ctx();
    const float eps = m_.f32("lm.eps");
    auto embed = [&](const std::string & name, const Ids & ids) { return ggml_get_rows(c, m_.tensor(name), g.input(ids, n)); };
    Tensor x = ggml_add(c, ggml_add(c, embed("emb.audio0", a), embed("emb.audio1", b)), embed("emb.text", text));
    if (clips) x = ggml_get_rows(c, ggml_concat(c, x, g.input(context, 2560, clips), 1), g.input(indices, n));
    x = ggml_rms_norm(c, x, eps);
    Tensor pos = positions(g, position_, n), mask = causal_mask(g, position_, n);
    std::vector<Tensor> bank;
    auto norm = [&](Tensor partial, int index, const std::string & name) {
        Tensor mixed = residual(g, bank, partial, m_.tensor("queries"), index, eps);
        return ggml_mul(c, ggml_rms_norm(c, mixed, eps), m_.tensor(name));
    };
    for (int l = 0; l < layers; ++l) {
        const auto p = "blk." + std::to_string(l) + ".";
        Tensor input = norm(x, 2 * l, p + "attn_norm");
        Tensor mixed = l % 4 == 3 ? attention(g, m_, l, input, *cache_, position_, pos, mask)
                                  : recurrent_.mix(g, m_, p, l - l / 4, input, eps);
        if (l % 4 == 0) {
            bank.push_back(x);
            x = mixed;
        } else x = ggml_add(c, x, mixed);
        Tensor h = norm(x, 2 * l + 1, p + "ffn_norm");
        x = ggml_add(c, x, l ? experts(g, m_, l, h) : dense(g, m_, h));
    }
    Tensor hidden = norm(x, 96, "out_norm");
    Tensor last = ggml_view_1d(c, hidden, 2560, (n - 1) * hidden->nb[1]);
    Tensor logits = mul_mat(c, m_.tensor(head == Head::Text ? "head.text" : "head.audio"), last);
    const float cap = m_.f32("lm.softcap");
    Tensor output = ggml_scale(c, ggml_tanh(c, ggml_scale(c, logits, 1.0f / cap)), cap);
    g.output(output);
    return output;
}

}  // namespace zonos3
