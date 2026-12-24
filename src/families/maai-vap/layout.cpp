#include "layout.h"

#include "encoder.h"
#include "error.h"

namespace maai_vap {
namespace {

const Storage f32 = float32_storage();

std::vector<TensorSpec> tensors(const ModelFile & m) {
    check_model_keys(m, "turn_taking", "checked");
    auto size = m.one_of("maai-vap.size", {"small", "medium", "medium+", "large"});
    auto require = [&](bool ok, const char * key) {
        if (!ok) throw Error(Fault::File, m.path() + ": invalid " + key + " for MaAI VAP " + size + "; " + m.remedy());
    };
    require(m.size("speech.sample_rate") == 16000 && m.size("maai-vap.frame_samples") == 1280, "audio frame");
    require(m.i32_array("maai-vap.bin_frames") == std::vector<int32_t>{3, 6, 9, 12}, "bin_frames");
    require(m.u32("maai-vap.input_delay_samples") == (size == "small" ? 0u : 80u), "input_delay_samples");
    const int d = m.size("maai-vap.dim"), heads = m.size("maai-vap.heads");
    const int ch = m.size("maai-vap.ch_layers"), cross = m.size("maai-vap.cross_layers");
    require(d <= 1024 && heads <= 16 && d == heads * 64, "attention dimensions");
    require(ch <= 4 && cross <= 8 && m.size("maai-vap.window") == 375, "transformer configuration");
    std::vector<TensorSpec> t;
    if (size == "small") cpc_tensors(m, t);
    if (size == "medium" || size == "medium+") mimi_tensors(m, t);
    if (size == "medium+") nemotron_tensors(m, t);
    if (size == "large") voxtral_tensors(m, t);
    t.push_back({"alibi", {heads}, f32});
    auto norm = [&](const std::string & p) {
        add_block(t, p, {{".weight", {d}, f32}, {".bias", {d}, f32}});
    };
    auto attention = [&](const std::string & p) {
        for (auto name : {"key", "query", "value", "proj"}) t.push_back({p + "." + name + ".weight", {d, d}, f32});
    };
    for (int i = 0; i < ch + cross; ++i) {
        std::string p = i < ch ? "ar_channel.layers." + std::to_string(i) : "ar.layers." + std::to_string(i - ch);
        attention(p + ".mha");
        norm(p + ".ln_self_attn");
        norm(p + ".ln_ffnetwork");
        add_block(t, p, {{".ffnetwork.0.weight", {d, 3 * d}, f32}, {".ffnetwork.3.weight", {3 * d, d}, f32}});
        if (i >= ch) {
            attention(p + ".mha_cross");
            norm(p + ".ln_src_attn");
            norm(p + ".ln_src_kv");
        }
    }
    norm("ar.combinator.ln");
    add_block(t, "ar.combinator.", {{"h0_a.weight", {d, d}, f32}, {"h0_b.weight", {d, d}, f32}});
    add_block(t, "va_classifier.", {{"weight", {d, 1}, f32}, {"bias", {1}, f32}});
    add_block(t, "vap_head.", {{"weight", {d, 256}, f32}, {"bias", {256}, f32}});
    return t;
}

}  // namespace

const Layout layout = {"maai-vap", 1, "convert the checkpoint again with reference/maai-vap/convert.py", tensors};

}  // namespace maai_vap
