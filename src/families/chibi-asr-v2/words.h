#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace chibi_asr_v2 {

/**
 * The tokens of `word`, one a character: each character as the vocabulary `tokens` writes it, or else its NFKC's
 * characters. A word that is not UTF-8, is empty or holds a character the vocabulary cannot write is refused.
 */
std::vector<int32_t> word_tokens(const std::string & word, const std::vector<std::string> & tokens);

/**
 * The words a request asks the beam search to prefer, Dictionary of the package's words.py: the states and the scores of
 * icefall's ContextGraph, an Aho-Corasick automaton, state 0 its root. A hypothesis gains the score for each token by
 * which it follows a word, keeps it at the word's end, and gives it back where it leaves the word unfinished. The
 * beam search adds the bonuses to every candidate before it chooses, where icefall adds them after.
 */
class Words {
public:
    /** The automaton of `words`, each the tokens of a word, each token worth `score`. */
    Words(const std::vector<std::vector<int32_t>> & words, double score, int32_t blank);

    /** The state after `token`; the blank keeps it. */
    int step(int state, int32_t token) const;

    /** What a state adds to the scores of the next tokens: `other` to those that continue no word, and nothing to the blank. */
    struct Bonuses {
        float other;
        std::vector<std::pair<int32_t, float>> tokens;
    };
    Bonuses bonuses(int state) const;

    /** What a hypothesis that ends in `state` gives back: the bonus of the word it has not finished, negative. */
    double final(int state) const { return -states_[(size_t) state].held; }

private:
    struct State {
        std::vector<std::pair<int32_t, int>> next;
        /** The longest proper suffix that is a state. */
        int fail = 0;
        /** The bonus a hypothesis has only while it is in the state, and what it gets for good on reaching it. */
        double held = 0, finished = 0;
    };

    /** The state `token` leads to from `state` along a word, or -1. */
    int next(int state, int32_t token) const;

    std::vector<State> states_;
    int32_t blank_;
};

}  // namespace chibi_asr_v2
