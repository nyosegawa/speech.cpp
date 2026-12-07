#include "decoder.h"

#include <algorithm>
#include <cmath>
#include <limits>

#include "error.h"

namespace cohere_transcribe {

/*
 * Activations are [channels, rows] (ne0 = channels). A head's channels are contiguous, the heads one after another.
 */

/**
 * The tensors that live for one chunk's decoding: each layer's cache of the self-attention's keys and values, a row per
 * position, and the cross-attention's keys [head_dim, frames, heads] and values [frames, head_dim, heads], the operands
 * of the attention's two products.
 */
struct Decoder::Session {
    std::unique_ptr<ggml_context, decltype(&ggml_free)> context{nullptr, ggml_free};
    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer{nullptr, ggml_backend_buffer_free};
    std::vector<ggml_tensor *> k, v, cross_k, cross_v;
};

Decoder::Decoder(const ModelFile & m, ggml_backend_t backend)
    : m_(m), backend_(backend),
      hidden_((int) m.u32("cohere-transcribe.decoder.hidden_size")),
      layers_((int) m.u32("cohere-transcribe.decoder.num_layers")),
      heads_((int) m.u32("cohere-transcribe.decoder.num_heads")),
      kv_heads_((int) m.u32("cohere-transcribe.decoder.num_kv_heads")),
      head_dim_((int) m.u32("cohere-transcribe.decoder.head_dim")),
      vocab_((int) m.u32("cohere-transcribe.decoder.vocab_size")),
      max_length_((int64_t) m.u32("cohere-transcribe.generation.max_length")),
      eos_(m.i32("cohere-transcribe.generation.eos_id")),
      eps_(m.f32("cohere-transcribe.decoder.norm_eps")),
      rope_theta_(m.f32("cohere-transcribe.decoder.rope_theta")) {}

Decoder::~Decoder() = default;

ggml_tensor * Decoder::rms_norm(ggml_context * ctx, ggml_tensor * x, const std::string & name) const {
    return ggml_mul(ctx, ggml_rms_norm(ctx, x, eps_), m_.tensor(name));
}

Generation Decoder::generate(const std::vector<float> & bridged, int64_t frames, const std::vector<int32_t> & prompt,
                             const std::function<bool(size_t)> & progress, const std::vector<int32_t> * forced,
                             std::vector<float> * logits) {
    const int64_t capacity = max_length_, kv_dim = (int64_t) kv_heads_ * head_dim_;
    Session s;
    s.context.reset(ggml_init({ggml_tensor_overhead() * (size_t) (4 * layers_), nullptr, true}));
    if (!s.context) throw Error(Fault::OutOfMemory, "cannot create the context of the decoder's caches");
    for (int l = 0; l < layers_; l++) {
        s.k.push_back(ggml_new_tensor_2d(s.context.get(), GGML_TYPE_F32, kv_dim, capacity));
        s.v.push_back(ggml_new_tensor_2d(s.context.get(), GGML_TYPE_F32, kv_dim, capacity));
        s.cross_k.push_back(ggml_new_tensor_3d(s.context.get(), GGML_TYPE_F32, head_dim_, frames, heads_));
        s.cross_v.push_back(ggml_new_tensor_3d(s.context.get(), GGML_TYPE_F32, frames, head_dim_, heads_));
    }
    s.buffer.reset(ggml_backend_alloc_ctx_tensors(s.context.get(), backend_));
    if (!s.buffer) throw Error(Fault::OutOfMemory, "cannot allocate the decoder's caches");
    ggml_backend_buffer_clear(s.buffer.get(), 0);

    // The cross-attention's keys and values of the chunk (CohereAsrV2CrossAttention), once.
    {
        std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)> allocator(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend_)),
                                                                              ggml_gallocr_free);
        if (!allocator) throw Error(Fault::OutOfMemory, "cannot create the decoder's allocator");
        Graph g;
        ggml_context * ctx = g.ctx();
        ggml_tensor * enc = g.input(bridged, hidden_, frames);
        for (int l = 0; l < layers_; l++) {
            const std::string p = "dec.blk." + std::to_string(l) + ".";
            ggml_tensor * k = ggml_reshape_3d(ctx, mul_mat(ctx, m_.tensor(p + "cross_k"), enc), head_dim_, heads_, frames);
            k = rms_norm(ctx, k, p + "cross_k_norm");
            g.copy(ggml_permute(ctx, k, 0, 2, 1, 3), s.cross_k[(size_t) l]);
            ggml_tensor * v = ggml_reshape_3d(ctx, mul_mat(ctx, m_.tensor(p + "cross_v"), enc), head_dim_, heads_, frames);
            g.copy(ggml_permute(ctx, v, 1, 2, 0, 3), s.cross_v[(size_t) l]);
        }
        g.compute(backend_, allocator.get());
    }

    // The graph of one step.
    std::unique_ptr<ggml_gallocr, decltype(&ggml_gallocr_free)> allocator(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend_)),
                                                                          ggml_gallocr_free);
    if (!allocator) throw Error(Fault::OutOfMemory, "cannot create the decoder's allocator");
    Graph g;
    ggml_context * ctx = g.ctx();
    ggml_tensor * token = g.input(std::vector<int32_t>{0}, 1);
    ggml_tensor * position = g.input(std::vector<int32_t>{0}, 1);
    std::vector<float> mask_values((size_t) capacity, -INFINITY);
    ggml_tensor * mask = g.input(mask_values, capacity, 1);
    const float scale = 1.0f / std::sqrt((float) head_dim_);
    ggml_tensor * x = ggml_get_rows(ctx, m_.tensor("dec.token_embd"), token);
    for (int l = 0; l < layers_; l++) {
        const std::string p = "dec.blk." + std::to_string(l) + ".";
        // CohereAsrV2Attention: causal self-attention, a key and value head for each heads_ / kv_heads_ query heads.
        ggml_tensor * h = rms_norm(ctx, x, p + "attn_norm");
        ggml_tensor * q = ggml_reshape_3d(ctx, mul_mat(ctx, m_.tensor(p + "attn_q"), h), head_dim_, heads_, 1);
        ggml_tensor * k = ggml_reshape_3d(ctx, mul_mat(ctx, m_.tensor(p + "attn_k"), h), head_dim_, kv_heads_, 1);
        ggml_tensor * v = mul_mat(ctx, m_.tensor(p + "attn_v"), h);
        q = rms_norm(ctx, q, p + "attn_q_norm");
        k = rms_norm(ctx, k, p + "attn_k_norm");
        q = ggml_rope_ext(ctx, q, position, nullptr, head_dim_, GGML_ROPE_TYPE_NEOX, 0, rope_theta_, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        k = ggml_rope_ext(ctx, k, position, nullptr, head_dim_, GGML_ROPE_TYPE_NEOX, 0, rope_theta_, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        g.expand(ggml_set_rows(ctx, s.k[(size_t) l], ggml_reshape_2d(ctx, k, kv_dim, 1), position));
        g.expand(ggml_set_rows(ctx, s.v[(size_t) l], v, position));
        ggml_tensor * keys = ggml_permute(ctx, ggml_reshape_3d(ctx, s.k[(size_t) l], head_dim_, kv_heads_, capacity), 0, 2, 1, 3);
        ggml_tensor * values = ggml_cont(ctx, ggml_permute(ctx, ggml_reshape_3d(ctx, s.v[(size_t) l], head_dim_, kv_heads_, capacity), 1, 2, 0, 3));
        ggml_tensor * qh = ggml_permute(ctx, q, 0, 2, 1, 3);
        ggml_tensor * weights = ggml_soft_max_ext(ctx, mul_mat(ctx, keys, qh), mask, scale, 0.0f);
        ggml_tensor * o = ggml_reshape_2d(ctx, ggml_cont(ctx, ggml_permute(ctx, mul_mat(ctx, values, weights), 0, 2, 1, 3)), hidden_, 1);
        x = ggml_add(ctx, x, mul_mat(ctx, m_.tensor(p + "attn_o"), o));

        // CohereAsrV2CrossAttention over the chunk's frames.
        h = rms_norm(ctx, x, p + "cross_norm");
        q = rms_norm(ctx, ggml_reshape_3d(ctx, mul_mat(ctx, m_.tensor(p + "cross_q"), h), head_dim_, heads_, 1), p + "cross_q_norm");
        weights = ggml_soft_max_ext(ctx, mul_mat(ctx, s.cross_k[(size_t) l], ggml_permute(ctx, q, 0, 2, 1, 3)), nullptr, scale, 0.0f);
        o = ggml_reshape_2d(ctx, ggml_cont(ctx, ggml_permute(ctx, mul_mat(ctx, s.cross_v[(size_t) l], weights), 0, 2, 1, 3)), hidden_, 1);
        x = ggml_add(ctx, x, mul_mat(ctx, m_.tensor(p + "cross_o"), o));

        h = rms_norm(ctx, x, p + "ffn_norm");
        h = ggml_mul(ctx, ggml_silu(ctx, mul_mat(ctx, m_.tensor(p + "ffn_gate"), h)), mul_mat(ctx, m_.tensor(p + "ffn_up"), h));
        x = ggml_add(ctx, x, mul_mat_f32_activations(ctx, m_.tensor(p + "ffn_down"), h));
    }
    ggml_tensor * out = mul_mat(ctx, m_.tensor("dec.token_embd"), rms_norm(ctx, x, "dec.norm"));
    g.output(out);

    Generation gen;
    std::vector<float> step_logits;
    const size_t limit = (size_t) std::max<int64_t>(0, max_length_ - (int64_t) prompt.size());
    std::vector<int32_t> sequence(prompt);
    bool first = true;
    for (size_t pos = 0; pos < sequence.size(); pos++) {
        mask_values[pos] = 0.0f;
        g.set(token, std::vector<int32_t>{sequence[pos]});
        g.set(position, std::vector<int32_t>{(int32_t) pos});
        g.set(mask, mask_values);
        if (first) {
            g.compute(backend_, allocator.get());
            first = false;
        } else {
            g.compute_again(backend_);
        }
        if (pos + 1 < prompt.size()) continue;
        // The logits of the next id, after the prompt's last.
        Graph::read(out, step_logits);
        const size_t written = gen.ids.size();
        int32_t next;
        if (forced) {
            if (written >= forced->size()) break;
            next = (*forced)[written];
        } else {
            next = (int32_t) (std::max_element(step_logits.begin(), step_logits.end()) - step_logits.begin());
        }
        if (logits) logits->insert(logits->end(), step_logits.begin(), step_logits.end());
        gen.ids.push_back(next);
        if (!progress(gen.ids.size())) return gen;
        if (next == eos_) break;
        if (gen.ids.size() >= limit) {
            gen.limited = true;
            break;
        }
        sequence.push_back(next);
    }
    return gen;
}

}  // namespace cohere_transcribe
