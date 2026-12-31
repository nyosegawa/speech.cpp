#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "model-file.h"

namespace chibi_asr_v2 {

/**
 * The fillers of a model file: the tokens that write one whole (tokenizer.fillers), their texts, and the tokens after
 * which one spelled in characters is left out: those of tokenizer.filler_before, and those that write a filler whole.
 */
class Fillers {
public:
    /** The fillers of `m`, whose vocabulary is `tokens`, which outlives them. */
    Fillers(const ModelFile & m, const std::vector<std::string> & tokens);

    /** Whether `id` writes a filler whole. */
    bool whole(int32_t id) const { return whole_[(size_t) id]; }

    /** Whether a filler spelled after `id` is left out. */
    bool follows(int32_t id) const { return follows_[(size_t) id]; }

    /**
     * The end in `ids` of the longest filler that its tokens from `at` on spell in characters, or `at` where they spell
     * none; and whether `ids` ends within a filler that more tokens could complete. A token that writes a filler whole is
     * no part of a spelled one.
     */
    std::pair<size_t, bool> spelled(const std::vector<int32_t> & ids, size_t at) const;

private:
    const std::vector<std::string> & tokens_;
    std::vector<std::string> texts_;
    std::vector<bool> whole_, follows_;
};

/**
 * The tokens a text shows, as they come: all of them, or, with the fillers left out, those the package's
 * without_fillers() keeps. It drops the tokens that write a filler whole, and each filler spelled in ordinary characters
 * at the start or after a token of Fillers::follows(), shown or dropped, one or more in a row.
 */
class ShownTokens {
public:
    /** Of a text without its `fillers`, or with them where `keep`. */
    ShownTokens(const Fillers & fillers, bool keep) : fillers_(fillers), keep_(keep) {}

    /**
     * The places in `ids`, the text's tokens so far, of the tokens shown after those of the calls before. A token waits
     * while more tokens could make it part of a spelled filler, unless the text has `ended`.
     */
    std::vector<size_t> take(const std::vector<int32_t> & ids, bool ended);

private:
    const Fillers & fillers_;
    bool keep_;
    /** The tokens decided, and whether a filler spelled after them is left out. */
    size_t decided_ = 0;
    bool open_ = true;
};

}  // namespace chibi_asr_v2
