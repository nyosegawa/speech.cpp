#pragma once

#include "qwen2-tokenizer.h"

namespace zonos3 {

enum class Mask { Plain, Transcript, Stream };

using Ids = std::vector<int32_t>;

/** The first turn includes the system prompt. Later turns start with the preceding turn's end token. */
struct SpeechPlan {
    std::vector<size_t> order;
    std::vector<Ids> turns;
    std::vector<int> budgets;
};

/** The text column of a prompt uses the text padding id at every row replaced by a clip embedding. */
class Text {
public:
    explicit Text(const ModelFile & model);
    /** Encodes chat text, including speaker, backchannel and pause surfaces. */
    Ids encode(const std::string & text) const;
    /** Decodes a transcript, keeping the speaker and pause surfaces and dropping control tokens. */
    std::string decode(const Ids & ids) const;
    /** Tests one vocabulary entry against the recognition sampler's mask. */
    bool allows(Mask mask, int id) const;
    /** Emits complete UTF-8 sequences and keeps the unfinished suffix for the next token. */
    std::string delta(std::string & suffix, int id) const;
    /** Constructs an offline or live recognition prompt, with the earlier words in its instruction budget. */
    Ids recognition(int frames, const std::string & instruction, const std::string & context, bool speakers, bool pauses, bool live,
                    bool * shortened = nullptr) const;
    /** Orders the voices by first appearance and splits speaker turns in pause mode. */
    SpeechPlan synthesis(const std::string & text, const std::string & instruction, const std::vector<std::pair<int, std::string>> & voices, bool pauses) const;

private:
    const ModelFile & m_;
    Qwen2Tokenizer bpe_;
    Ids letters_, numbers_, zeros_;
    std::vector<double> edges_;
    std::vector<std::string> tags_;
    int offset_, speaker_, backchannel_, pause_;
    void plain(Ids & ids, const std::vector<uint32_t> & s, size_t begin, size_t end) const;
};

}  // namespace zonos3
