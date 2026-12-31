#include "words.h"

#include <optional>
#include <unordered_map>

#include "error.h"
#include "unicode.h"
#include "utf8.h"

namespace chibi_asr_v2 {

std::vector<int32_t> word_tokens(const std::string & word, const std::vector<std::string> & tokens) {
    const std::optional<std::vector<uint32_t>> text = decode_utf8(word);
    if (!text) throw Error(Fault::InvalidArgument, "a keyword is not valid UTF-8; give the keywords in UTF-8");
    std::unordered_map<std::string, int32_t> index;
    for (size_t i = 0; i < tokens.size(); i++) index.emplace(tokens[i], (int32_t) i);
    std::vector<int32_t> out;
    for (uint32_t c : *text) {
        const bool written = index.count(encode_utf8({c})) > 0;
        for (uint32_t d : written ? std::vector<uint32_t>{c} : nfkc({c}, UnicodeVersion::V15)) {
            const auto at = index.find(encode_utf8({d}));
            if (at == index.end()) {
                throw Error(Fault::InvalidArgument, "the keyword \"" + word + "\" has \"" + encode_utf8({d}) +
                                                        "\", which the model's vocabulary cannot write; spell the word without it, or leave it out");
            }
            out.push_back(at->second);
        }
    }
    if (out.empty()) throw Error(Fault::InvalidArgument, "an empty keyword cannot be registered");
    return out;
}

Words::Words(const std::vector<std::vector<int32_t>> & words, double score, int32_t blank) : states_(1), blank_(blank) {
    for (const std::vector<int32_t> & word : words) {
        int state = 0;
        for (int32_t token : word) {
            int after = next(state, token);
            if (after < 0) {
                after = (int) states_.size();
                states_[(size_t) state].next.push_back({token, after});
                const double held = states_[(size_t) state].held + score;
                states_.emplace_back();
                states_.back().held = held;
            }
            state = after;
        }
        states_[(size_t) state].finished = states_[(size_t) state].held;
    }
    // Breadth first, so that a state's suffix, which is shorter, has its own by then.
    std::vector<int> queue{0};
    for (size_t i = 0; i < queue.size(); i++) {
        const int state = queue[i];
        for (const auto & [token, after] : states_[(size_t) state].next) {
            State & s = states_[(size_t) after];
            if (state != 0) s.fail = step(states_[(size_t) state].fail, token);
            s.finished += states_[(size_t) s.fail].finished;
            queue.push_back(after);
        }
    }
}

int Words::next(int state, int32_t token) const {
    for (const auto & [t, after] : states_[(size_t) state].next) {
        if (t == token) return after;
    }
    return -1;
}

int Words::step(int state, int32_t token) const {
    if (token == blank_) return state;
    for (;;) {
        const int after = next(state, token);
        if (after >= 0) return after;
        if (state == 0) return 0;
        state = states_[(size_t) state].fail;
    }
}

Words::Bonuses Words::bonuses(int state) const {
    const double held = states_[(size_t) state].held;
    Bonuses b;
    // A token that continues no word leads to the root.
    b.other = (float) -held;
    for (int suffix = state;; suffix = states_[(size_t) suffix].fail) {
        for (const auto & [token, unused] : states_[(size_t) suffix].next) {
            const State & after = states_[(size_t) step(state, token)];
            b.tokens.push_back({token, (float) (after.held - held + after.finished)});
        }
        if (suffix == 0) return b;
    }
}

}  // namespace chibi_asr_v2
