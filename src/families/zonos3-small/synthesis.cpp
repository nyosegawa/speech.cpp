#include "synthesis.h"

#include <algorithm>
#include <cmath>
#include <numeric>

#include "error.h"
#include "input.h"

namespace zonos3 {

Sampler::Sampler(Sampling settings, uint64_t seed) : settings_(settings), rng_((uint32_t) seed) {
    if (!std::isfinite(settings.temperature) || settings.temperature < 0 || settings.top_k < 0 ||
        !(settings.top_p >= 0 && settings.top_p <= 1) || !(settings.penalty > 0 && std::isfinite(settings.penalty)))
        throw Error(Fault::OutOfRange, "invalid ZONOS3-Small temperature, top_k, top_p or repetition penalty");
}

Codes Sampler::sample(const std::vector<float> & logits, const Controls & ctl) {
    if (logits.size() != 40980) throw Error(Fault::InvalidArgument, "expected ten ZONOS3-Small audio heads");
    const auto & s = settings_;
    const int k = s.temperature == 0 ? 1 : s.top_k ? std::min(128, s.top_k) : 128;
    Codes row;
    std::vector<int> ids(4097);
    for (int column = 0; column < 10; ++column) {
        const float draw = (rng_() & 0xffffffu) * (1.0f / 16777216);
        if (ctl.force[column] >= 0) {
            row[column] = ctl.force[column];
            continue;
        }
        const int valid = 4096 + (int) ctl.allow_end[column];
        const float * start = logits.data() + column * 4098;
        std::vector<float> scores(start, start + valid);
        if (column < 6) {
            for (int j = 0; j < std::min(seen_, 96); ++j) {
                const int id = recent_[j][column];
                if (id < 4096) scores[id] = start[id] > 0 ? start[id] / s.penalty : start[id] * s.penalty;
            }
        }
        for (float & score : scores) {
            if (s.temperature) score /= std::max(1e-8f, s.temperature);
            if (!std::isfinite(score)) throw Error(Fault::Device, "ZONOS3-Small produced a non-finite audio score");
        }
        std::iota(ids.begin(), ids.end(), 0);
        std::partial_sort(ids.begin(), ids.begin() + k, ids.begin() + valid, [&](int i, int j) {
            return scores[i] == scores[j] ? i < j : scores[i] > scores[j];
        });
        float total = 0;
        const float first = scores[ids[0]];
        for (int i = 0; i < k; ++i) {
            float & w = scores[ids[i]];
            w = std::exp(w - first);
            total += w;
        }
        float kept = 0;
        int count = 0;
        while (count < k && kept <= s.top_p * total) kept += scores[ids[count++]];
        float sum = 0;
        row[column] = ids[count - 1];
        for (int i = 0; i < count; ++i) {
            sum += scores[ids[i]];
            if (sum > draw * kept) {
                row[column] = ids[i];
                break;
            }
        }
    }
    rng_();
    recent_[seen_++ % 96] = row;
    return row;
}

Speech speak(const ModelFile & m, ggml_backend_t backend, const std::string & words, const std::string & instructions,
             const std::vector<Voice> & voices, bool pauses, int limit, Sampling settings, uint64_t seed, AudioStream::Sink sink,
             const std::function<bool()> & stopped) {
    Text text(m);
    Sampler sampler(settings, seed);
    std::vector<std::pair<int, std::string>> refs;
    for (auto & v : voices) refs.emplace_back((int) (v.latents.size() / 1024), v.transcript);
    const auto plan = text.synthesis(words, instructions, refs, pauses);
    const bool capped = limit > 0;
    int left = capped ? limit : m.size("zac.max_frames");
    size_t capacity = left + 10 * plan.turns.size() - 1;
    for (const auto & ids : plan.turns) capacity += ids.size();
    if (capacity > 16384) throw Error(Fault::OutOfRange, "shorten the ZONOS3-Small prompt and output to 16384 rows", "text");
    Backbone net(m, backend, (int) capacity);
    std::vector<float> context;
    for (auto i : plan.order) {
        auto projected = Input(m, backend).compress(Use::Voice, voices[i].latents);
        context.insert(context.end(), projected.begin(), projected.end());
    }
    AudioStream audio(m, backend, std::move(sink));
    bool limited = false;
    for (size_t i = 0; i < plan.turns.size(); ++i) {
        if (stopped()) return {true, false};
        auto logits = net.prompt(plan.turns[i], context, Head::Audio);
        context.clear();
        AudioSpan span(capped && plan.turns.size() == 1 ? left : std::min(left, plan.budgets[i]));
        Codes row;
        while (!span.complete()) {
            if (stopped()) return {true, false};
            row = sampler.sample(logits, span.controls());
            if (auto frame = span.push(row)) {
                if (!audio.push(*frame)) return {true, false};
                --left;
            }
            if (!span.complete()) logits = net.run({{m.size("text.pad"), row[0], row[1]}}, {}, Head::Audio);
        }
        limited |= span.limited();
        if (i + 1 == plan.turns.size()) break;
        if (!left) {
            limited = true;
            break;
        }
        net.run({{m.size("text.pad"), row[0], row[1]}}, {}, Head::Audio);
    }
    return {stopped() || !audio.end(), limited};
}

}  // namespace zonos3
