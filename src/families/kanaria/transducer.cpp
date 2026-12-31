#include "transducer.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <utility>

namespace kanaria {

Decoder::Decoder(StatelessSteps & steps, int beam_size) : steps_(steps), beam_size_(beam_size) {}

Decoding Decoder::greedy(const std::vector<float> & encoded, const DecodingProgress & progress) {
    StatelessSteps::Greedy found = steps_.start_greedy();
    steps_.advance(found, encoded, 0, progress);
    Decoding d;
    static_cast<EmittedTokens &>(d) = std::move(found.tokens);
    d.graphs = found.heard.graphs;
    return d;
}

namespace {

/** f32::total_cmp() of Rust: the order of the values' bits, negative values reversed, so that -0 < +0. */
int total_cmp(float a, float b) {
    int32_t x, y;
    std::memcpy(&x, &a, sizeof x);
    std::memcpy(&y, &b, sizeof y);
    x ^= (int32_t) ((uint32_t) (x >> 31) >> 1);
    y ^= (int32_t) ((uint32_t) (y >> 31) >> 1);
    return x < y ? -1 : x > y ? 1 : 0;
}

float log_add_exp(float a, float b) {
    const float top = std::max(a, b);
    if (std::isinf(top)) return top;
    return top + std::log(std::exp(a - top) + std::exp(b - top));
}

/** A node of the arena of token prefixes: the prefix's last token, its parent, its tokens' count and its context. */
struct Prefix {
    int parent;
    int32_t token;
    int count;
    Context context;
    std::vector<std::pair<int32_t, int>> children;
};

/** A node of the arena of alignments: the frame of the prefix's last token and the alignment of the tokens before. */
struct Alignment {
    int parent;
    int64_t frame;
};

struct Active {
    float score;
    int prefix, alignment;
};

/** A candidate of a frame: its prefix, existing or a new child, its state, and the path it keeps. */
struct Pending {
    int prefix = -1, parent = -1;
    int32_t new_token = -1;
    int count = 0;
    Context context{};
    float score = 0, best_path = 0;
    int source_alignment = 0;
    int64_t emitted_frame = -1;
    int source = 0;
    int32_t token = 0;
};

int child_of(const std::vector<Prefix> & arena, int parent, int32_t token) {
    for (const auto & c : arena[(size_t) parent].children) {
        if (c.first == token) return c.second;
    }
    return -1;
}

int active_index(const std::vector<Active> & beam, int prefix) {
    for (size_t i = 0; i < beam.size(); i++) {
        if (beam[i].prefix == prefix) return (int) i;
    }
    return -1;
}

/** pending_ranking_order() with the raw search scores: the higher score first, then the source, then the token. */
bool ranks_before(const Pending & a, const Pending & b) {
    const int c = total_cmp(b.score, a.score);
    if (c != 0) return c < 0;
    if (a.source != b.source) return a.source < b.source;
    return a.token < b.token;
}

}  // namespace

Decoding Decoder::beam(const std::vector<float> & encoded, const DecodingProgress & progress) {
    const StatelessTransducer & t = steps_.transducer();
    const int64_t w = t.width(), frames = (int64_t) (encoded.size() / (size_t) w);
    const int vocab = t.vocab(), blank = t.blank(), size = beam_size_;
    Decoding d;
    StatelessSteps::Heard heard;
    std::vector<Prefix> prefixes = {{-1, -1, 0, t.initial_context(), {}}};
    std::vector<Alignment> alignments = {{-1, -1}};
    std::vector<Active> beam = {{0.0f, 0, 0}};
    for (int64_t frame = 0; frame < frames; frame++) {
        if (progress && !progress((double) frame / (double) frames)) break;
        // The contexts of the beam, each once in the order they first appear, and each hypothesis's row.
        std::vector<Context> contexts;
        std::vector<size_t> rows;
        for (const Active & h : beam) {
            const Context & c = prefixes[(size_t) h.prefix].context;
            auto at = std::find(contexts.begin(), contexts.end(), c);
            rows.push_back((size_t) (at - contexts.begin()));
            if (at == contexts.end()) contexts.push_back(c);
        }
        // The logits of the frame with each context, [contexts, vocab] row-major.
        const std::vector<float> decoded = steps_.decoded(heard, contexts);
        Graph g;
        ggml_tensor * f = g.input(std::vector<float>(encoded.begin() + (ptrdiff_t) (frame * w), encoded.begin() + (ptrdiff_t) ((frame + 1) * w)), w, 1);
        ggml_tensor * out = t.joiner(g.ctx(), f, g.input(decoded, w, (int64_t) contexts.size()));
        g.output(out);
        steps_.compute(g, heard);
        const std::vector<float> logits = Graph::read(out);
        // Each row's best `size` tokens other than the blank, by score then id, its maximum and its log-normalizer.
        std::vector<std::vector<std::pair<int32_t, float>>> top(contexts.size());
        std::vector<float> normalizer(contexts.size());
        for (size_t r = 0; r < contexts.size(); r++) {
            const float * row = &logits[r * (size_t) vocab];
            float maximum = -INFINITY;
            auto & best = top[r];
            for (int32_t token = 0; token < vocab; token++) {
                const float score = row[token];
                if (total_cmp(score, maximum) > 0) maximum = score;
                if (token == blank) continue;
                const auto before = [](const std::pair<int32_t, float> & x, const std::pair<int32_t, float> & y) {
                    const int c = total_cmp(y.second, x.second);
                    return c != 0 ? c < 0 : x.first < y.first;
                };
                const std::pair<int32_t, float> candidate{token, score};
                if ((int) best.size() == size && !before(candidate, best.back())) continue;
                best.insert(std::upper_bound(best.begin(), best.end(), candidate, before), candidate);
                if ((int) best.size() > size) best.pop_back();
            }
            float sum = 0;
            for (int32_t token = 0; token < vocab; token++) sum += std::exp(row[token] - maximum);
            normalizer[r] = std::log(sum) + maximum;
        }
        const auto log_probability = [&](size_t row, int32_t token) { return logits[row * (size_t) vocab + (size_t) token] - normalizer[row]; };

        std::vector<Pending> candidates;
        for (size_t i = 0; i < beam.size(); i++) {
            const Active & h = beam[i];
            const Prefix & source = prefixes[(size_t) h.prefix];
            Pending blank_candidate;
            blank_candidate.prefix = h.prefix;
            blank_candidate.count = source.count;
            blank_candidate.context = source.context;
            blank_candidate.score = blank_candidate.best_path = h.score + log_probability(rows[i], blank);
            blank_candidate.source_alignment = h.alignment;
            blank_candidate.source = (int) i;
            blank_candidate.token = blank;
            // The same tokens emitted on this frame by the hypothesis whose prefix is this one's parent.
            const int parent = source.parent >= 0 ? active_index(beam, source.parent) : -1;
            if (parent >= 0) {
                const float emitted = beam[(size_t) parent].score + log_probability(rows[(size_t) parent], source.token);
                blank_candidate.score = log_add_exp(blank_candidate.score, emitted);
                const int c = total_cmp(emitted, blank_candidate.best_path);
                if (c > 0 || (c == 0 && std::make_pair(parent, source.token) < std::make_pair(blank_candidate.source, blank_candidate.token))) {
                    blank_candidate.best_path = emitted;
                    blank_candidate.source_alignment = beam[(size_t) parent].alignment;
                    blank_candidate.emitted_frame = frame;
                    blank_candidate.source = parent;
                    blank_candidate.token = source.token;
                }
            }
            candidates.push_back(blank_candidate);
            for (const auto & [token, score] : top[rows[i]]) {
                const int child = child_of(prefixes, h.prefix, token);
                // An active child's blank candidate merges this path.
                if (child >= 0 && active_index(beam, child) >= 0) continue;
                Pending p;
                p.prefix = child;
                p.parent = child >= 0 ? -1 : h.prefix;
                p.new_token = child >= 0 ? -1 : token;
                p.count = source.count + 1;
                p.context = {source.context[1], token};
                p.score = p.best_path = h.score + (score - normalizer[rows[i]]);
                p.source_alignment = h.alignment;
                p.emitted_frame = frame;
                p.source = (int) i;
                p.token = token;
                candidates.push_back(p);
            }
        }
        // Of the candidates with the same count and context, the best alone; then the `size` best.
        std::sort(candidates.begin(), candidates.end(), [](const Pending & a, const Pending & b) {
            if (a.count != b.count) return a.count < b.count;
            if (a.context != b.context) return a.context < b.context;
            return ranks_before(a, b);
        });
        std::vector<Pending> survivors;
        for (const Pending & c : candidates) {
            if (!survivors.empty() && survivors.back().count == c.count && survivors.back().context == c.context) continue;
            survivors.push_back(c);
        }
        std::sort(survivors.begin(), survivors.end(), ranks_before);
        if ((int) survivors.size() > size) survivors.resize((size_t) size);
        std::vector<Active> next;
        for (const Pending & c : survivors) {
            int prefix = c.prefix;
            if (prefix < 0) {
                prefix = child_of(prefixes, c.parent, c.new_token);
                if (prefix < 0) {
                    const Prefix & parent = prefixes[(size_t) c.parent];
                    prefixes.push_back({c.parent, c.new_token, parent.count + 1, {parent.context[1], c.new_token}, {}});
                    prefix = (int) prefixes.size() - 1;
                    prefixes[(size_t) c.parent].children.push_back({c.new_token, prefix});
                }
            }
            int alignment = c.source_alignment;
            if (c.emitted_frame >= 0) {
                alignments.push_back({c.source_alignment, c.emitted_frame});
                alignment = (int) alignments.size() - 1;
            }
            next.push_back({c.score, prefix, alignment});
        }
        beam = std::move(next);
    }
    // The best per token, counting the initial context's two, then by score, then by prefix.
    const auto per_token = [&](const Active & h) { return h.score / (float) (prefixes[(size_t) h.prefix].count + 2); };
    std::sort(beam.begin(), beam.end(), [&](const Active & a, const Active & b) {
        int c = total_cmp(per_token(b), per_token(a));
        if (c != 0) return c < 0;
        c = total_cmp(b.score, a.score);
        if (c != 0) return c < 0;
        return a.prefix < b.prefix;
    });
    const Active & best = beam.front();
    d.graphs = heard.graphs;
    d.score = best.score;
    for (int p = best.prefix; prefixes[(size_t) p].parent >= 0; p = prefixes[(size_t) p].parent) d.ids.push_back(prefixes[(size_t) p].token);
    for (int a = best.alignment; alignments[(size_t) a].parent >= 0; a = alignments[(size_t) a].parent) d.frames.push_back(alignments[(size_t) a].frame);
    std::reverse(d.ids.begin(), d.ids.end());
    std::reverse(d.frames.begin(), d.frames.end());
    return d;
}

}  // namespace kanaria
