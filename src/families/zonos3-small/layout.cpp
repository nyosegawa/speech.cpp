#include "layout.h"

#include <cmath>

#include "backbone.h"
#include "codec.h"
#include "error.h"
#include "expert-placement.h"
#include "input.h"
#include "synthesis.h"

namespace zonos3 {
namespace {

std::vector<TensorSpec> weights(const ModelFile & m, bool tts) {
    check_model_keys(m, tts ? "synthesis" : "recognition", "checked");
    const Text text(m);
    if (m.size("speech.sample_rate") != 44100 || m.size("text.pad") != 41088 ||
        m.size("text.end") >= 41088 || m.size("text.more") >= 41088)
        throw Error(Fault::File, m.path() + ": invalid ZONOS3-Small sample rate or text vocabulary; " + m.remedy());
    auto t = input_tensors(m);
    const auto lm = backbone_tensors(m);
    t.insert(t.end(), lm.begin(), lm.end());
    if (tts) {
        if (m.str("wave.sha256").size() != 64 || m.size("zac.max_frames") > 256 || m.size("lm.top_k") > 128 ||
            !std::isfinite(m.f32("lm.temperature")) || m.f32("lm.temperature") < 0 ||
            !(m.f32("lm.top_p") >= 0 && m.f32("lm.top_p") <= 1) ||
            !(m.f32("lm.penalty") > 0 && std::isfinite(m.f32("lm.penalty"))))
            throw Error(Fault::File, m.path() + ": invalid ZONOS3-Small synthesis parameters; " + m.remedy());
        const auto codec = codec_tensors(m);
        t.insert(t.end(), codec.begin(), codec.end());
    }
    return t;
}

constexpr const char * remedy = "convert the pinned checkpoint with reference/zonos3-small/convert.py";

}  // namespace

bool is_expert(const std::string & name) {
    if (layer_of(name) < 1) return false;
    const auto part = name.substr(name.rfind('.') + 1);
    return part == "up" || part == "gate" || part == "down";
}

const Layout asr_layout{"zonos3-small-asr", 1, remedy, [](const ModelFile & m) { return weights(m, false); }};
const Layout tts_layout{"zonos3-small-tts", 1, remedy, [](const ModelFile & m) { return weights(m, true); }};

}  // namespace zonos3
