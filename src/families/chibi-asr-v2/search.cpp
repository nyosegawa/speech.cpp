#include "search.h"

#include <algorithm>
#include <cmath>
#include <utility>

#include "graph.h"

namespace chibi_asr_v2 {

Search::Search(StatelessSteps & steps, SearchSettings settings) : steps_(steps), settings_(std::move(settings)) {
    if (settings_.beam == 1 && !settings_.words) {
        greedy_ = steps_.start_greedy();
    } else {
        hypotheses_.emplace_back();
        hypotheses_[0].context = steps_.transducer().initial_context();
    }
}

void Search::advance(const std::vector<float> & encoded, const DecodingProgress & progress) {
    if (greedy_) {
        steps_.advance(*greedy_, encoded, settings_.blank_penalty, progress);
        return;
    }
    const size_t width = (size_t) steps_.transducer().width(), frames = encoded.size() / width;
    for (size_t t = 0; t < frames; t++) {
        if (progress && !progress((double) t / (double) frames)) return;
        step(&encoded[t * width]);
        settle();
        frame_++;
    }
}

namespace {

struct Candidate {
    float score;
    size_t source;
    int32_t token;
};

}  // namespace

void Search::step(const float * frame) {
    const StatelessTransducer & t = steps_.transducer();
    const int64_t width = t.width();
    const size_t vocab = (size_t) t.vocab(), blank = (size_t) t.blank();
    // The contexts of the hypotheses, each once, and each hypothesis's row.
    std::vector<StatelessContext> contexts;
    std::vector<size_t> rows;
    for (const Hypothesis & h : hypotheses_) {
        const auto at = std::find(contexts.begin(), contexts.end(), h.context);
        rows.push_back((size_t) (at - contexts.begin()));
        if (at == contexts.end()) contexts.push_back(h.context);
    }
    const std::vector<float> decoded = steps_.decoded(heard_, contexts);
    std::vector<float> penalty(vocab, 0.0f);
    penalty[blank] = -settings_.blank_penalty;
    Graph g(64);
    ggml_tensor * logits = t.joiner(g.ctx(), g.input(std::vector<float>(frame, frame + width), width, 1), g.input(decoded, width, (int64_t) contexts.size()));
    logits = ggml_add(g.ctx(), logits, g.input(penalty, (int64_t) vocab));
    ggml_tensor * probabilities = ggml_soft_max(g.ctx(), logits);
    g.output(logits);
    g.output(probabilities);
    steps_.compute(g, heard_);
    const std::vector<float> logit = Graph::read(logits), probability = Graph::read(probabilities);
    // The logarithm of each row's sum of exponentials: its largest logit less the logarithm of its probability.
    std::vector<float> normalizer;
    for (size_t r = 0; r < contexts.size(); r++) {
        const float * p = &probability[r * vocab];
        const size_t top = (size_t) (std::max_element(p, p + vocab) - p);
        normalizer.push_back(logit[r * vocab + top] - std::log(p[top]));
    }

    // The best of every hypothesis and token, the higher score first and of equal ones the earlier, in float32 as the
    // package computes them.
    std::vector<Candidate> best;
    std::vector<float> scores(vocab);
    for (size_t i = 0; i < hypotheses_.size(); i++) {
        const float * row = &logit[rows[i] * vocab];
        const float n = normalizer[rows[i]], score = (float) hypotheses_[i].score;
        for (size_t k = 0; k < vocab; k++) scores[k] = row[k] - n + score;
        if (settings_.words) {
            const Words::Bonuses bonuses = settings_.words->bonuses(hypotheses_[i].word);
            const float silent = scores[blank];
            for (float & s : scores) s += bonuses.other;
            for (const auto & [token, bonus] : bonuses.tokens) scores[(size_t) token] = row[token] - n + score + bonus;
            scores[blank] = silent;
        }
        for (size_t k = 0; k < vocab; k++) {
            if ((int) best.size() == settings_.beam && !(scores[k] > best.back().score)) continue;
            const auto after = std::upper_bound(best.begin(), best.end(), scores[k], [](float s, const Candidate & c) { return s > c.score; });
            best.insert(after, {scores[k], i, (int32_t) k});
            if ((int) best.size() > settings_.beam) best.pop_back();
        }
    }

    std::vector<Hypothesis> next;
    for (const Candidate & c : best) {
        Hypothesis h = hypotheses_[c.source];
        h.score = c.score;
        if ((size_t) c.token != blank) {
            h.tokens.ids.push_back(c.token);
            h.tokens.frames.push_back(frame_);
            h.context = {h.context[1], c.token};
            if (settings_.words) h.word = settings_.words->step(h.word, c.token);
        }
        const auto same = std::find_if(next.begin(), next.end(), [&](const Hypothesis & other) { return other.tokens.ids == h.tokens.ids; });
        if (same == next.end()) {
            next.push_back(std::move(h));
        } else {
            same->score = std::max(same->score, h.score) + std::log1p(std::exp(-std::fabs(same->score - h.score)));
        }
    }
    hypotheses_ = std::move(next);
}

void Search::settle() {
    size_t common = hypotheses_[0].tokens.ids.size();
    for (const Hypothesis & h : hypotheses_) {
        const std::vector<int32_t> & a = hypotheses_[0].tokens.ids, & b = h.tokens.ids;
        common = std::min(common, b.size());
        common = (size_t) (std::mismatch(a.begin(), a.begin() + (ptrdiff_t) common, b.begin()).first - a.begin());
    }
    if (common == 0) return;
    // A token's frame is the best hypothesis's, the first.
    const EmittedTokens & first = hypotheses_[0].tokens;
    settled_.ids.insert(settled_.ids.end(), first.ids.begin(), first.ids.begin() + (ptrdiff_t) common);
    settled_.frames.insert(settled_.frames.end(), first.frames.begin(), first.frames.begin() + (ptrdiff_t) common);
    for (Hypothesis & h : hypotheses_) {
        h.tokens.ids.erase(h.tokens.ids.begin(), h.tokens.ids.begin() + (ptrdiff_t) common);
        h.tokens.frames.erase(h.tokens.frames.begin(), h.tokens.frames.begin() + (ptrdiff_t) common);
    }
}

std::vector<std::vector<int32_t>> Search::open() const {
    if (greedy_) return {{}};
    std::vector<std::vector<int32_t>> out;
    for (const Hypothesis & h : hypotheses_) out.push_back(h.tokens.ids);
    return out;
}

EmittedTokens Search::best() const {
    if (greedy_) return greedy_->tokens;
    const Hypothesis * best = nullptr;
    double best_score = 0;
    for (const Hypothesis & h : hypotheses_) {
        const double unfinished = settings_.words ? settings_.words->final(h.word) : 0;
        const double score = (h.score + unfinished) / (double) (settled_.ids.size() + h.tokens.ids.size() + h.context.size());
        if (best && !(score > best_score)) continue;
        best = &h;
        best_score = score;
    }
    EmittedTokens out = settled_;
    out.ids.insert(out.ids.end(), best->tokens.ids.begin(), best->tokens.ids.end());
    out.frames.insert(out.frames.end(), best->tokens.frames.begin(), best->tokens.frames.end());
    return out;
}

}  // namespace chibi_asr_v2
