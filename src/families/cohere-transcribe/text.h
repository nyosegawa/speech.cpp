#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "model-file.h"

namespace cohere_transcribe {

/**
 * The text of the ids the decoder writes, as CohereAsrV2Processor.decode() gives it: the tokenizer's decoding without
 * its special tokens, whose decoder turns each "▁" into a space, the byte pieces into the UTF-8 they spell, and strips
 * one leading space, and Python's strip() of the result; and the texts of a long audio's chunks joined as the
 * processor joins them.
 */
class Text {
public:
    explicit Text(const ModelFile & m);

    /** The text of `ids`. */
    std::string decode(const std::vector<int32_t> & ids) const;

    /**
     * The texts of the chunks of one audio joined: the empty ones left out, without a separator for a language of
     * output.unspaced_languages, or for an undetected language (`language` none) whose joined text is written mostly in
     * the characters of output.unspaced_ranges, and with a space otherwise. `language` is a code of general.languages.
     */
    std::string join(const std::vector<std::string> & texts, const std::optional<std::string> & language) const;

private:
    /** Whether most of the letters of `text` lie in output.unspaced_ranges (_is_chinese_or_japanese_script()). */
    bool unspaced_script(const std::string & text) const;

    std::vector<std::string> tokens_;
    std::vector<bool> special_;
    std::vector<std::string> unspaced_languages_;
    std::vector<std::pair<uint32_t, uint32_t>> unspaced_ranges_;
};

}  // namespace cohere_transcribe
