#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include "stateless-transducer.h"
#include "words.h"

namespace chibi_asr_v2 {

/** How a request searches: with one hypothesis and no words greedily, and by beam search otherwise. */
struct SearchSettings {
    /** The hypotheses kept. */
    int beam = 1;
    /** What is taken from the logit of the blank. */
    float blank_penalty = 0;
    /** The words to prefer, or null. */
    std::shared_ptr<const Words> words;
};

/**
 * The package's search.py: greedy search, or modified beam search, over the encoder's frames as they come. Both write at
 * most one token on a frame.
 *
 * The beam search keeps the settings' `beam` best hypotheses. On each frame every hypothesis goes on by every token, the
 * blank among them, its score the sum of the log-probabilities, of the bonuses of the words and of its own so far, and
 * the best go on; those with the same tokens are one hypothesis, their probabilities added. The best at any moment is the
 * one of the highest score over its length, the two tokens of the first context counted, without the bonus of a word it
 * has not finished.
 */
class Search {
public:
    /** A search by the steps of `steps`, before its first frame. */
    Search(StatelessSteps & steps, SearchSettings settings);

    /** Takes the frames of `encoded`, [T, joint width] row-major; told to stop by `progress`, it leaves the rest out. */
    void advance(const std::vector<float> & encoded, const DecodingProgress & progress = {});

    /** The tokens that no frame to come changes: those every hypothesis starts with. They only grow. */
    const EmittedTokens & settled() const { return greedy_ ? greedy_->tokens : settled_; }

    /** What each hypothesis goes on with after the settled tokens; greedily all are settled. */
    std::vector<std::vector<int32_t>> open() const;

    /** The tokens of the best hypothesis, the settled ones first. */
    EmittedTokens best() const;

    /** The graphs the search computed, each a round trip to the backend. */
    size_t graphs() const { return greedy_ ? greedy_->heard.graphs : heard_.graphs; }

private:
    /** A hypothesis: its tokens after the settled ones, its score, the bonuses included, and the state of the words. */
    struct Hypothesis {
        EmittedTokens tokens;
        double score = 0;
        int word = 0;
        StatelessContext context;
    };

    void step(const float * frame);
    /** Moves the tokens that every hypothesis starts with to the settled ones. */
    void settle();

    StatelessSteps & steps_;
    SearchSettings settings_;
    std::optional<StatelessSteps::Greedy> greedy_;
    std::vector<Hypothesis> hypotheses_;
    EmittedTokens settled_;
    StatelessSteps::Heard heard_;
    int64_t frame_ = 0;
};

}  // namespace chibi_asr_v2
