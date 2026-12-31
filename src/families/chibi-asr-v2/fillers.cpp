#include "fillers.h"

#include <algorithm>

namespace chibi_asr_v2 {

Fillers::Fillers(const ModelFile & m, const std::vector<std::string> & tokens) : tokens_(tokens), whole_(tokens.size(), false), follows_(tokens.size(), false) {
    for (int32_t id : m.i32_array("chibi-asr-v2.tokenizer.fillers")) {
        whole_[(size_t) id] = follows_[(size_t) id] = true;
        texts_.push_back(tokens[(size_t) id]);
    }
    for (int32_t id : m.i32_array("chibi-asr-v2.tokenizer.filler_before")) follows_[(size_t) id] = true;
}

std::pair<size_t, bool> Fillers::spelled(const std::vector<int32_t> & ids, size_t at) const {
    size_t end = at;
    bool unfinished = false;
    for (const std::string & text : texts_) {
        size_t i = at, written = 0;
        for (; i < ids.size() && written < text.size(); i++) {
            if (whole(ids[i])) break;
            const std::string & token = tokens_[(size_t) ids[i]];
            if (text.compare(written, token.size(), token) != 0) break;
            written += token.size();
        }
        if (written == text.size()) end = std::max(end, i);
        else unfinished = unfinished || i == ids.size();
    }
    return {end, unfinished};
}

std::vector<size_t> ShownTokens::take(const std::vector<int32_t> & ids, bool ended) {
    std::vector<size_t> shown;
    while (decided_ < ids.size()) {
        const int32_t id = ids[decided_];
        const bool whole = !keep_ && fillers_.whole(id);
        if (!keep_ && !whole && open_) {
            const auto [end, unfinished] = fillers_.spelled(ids, decided_);
            if (unfinished && !ended) break;
            if (end > decided_) {
                decided_ = end;
                continue;
            }
        }
        open_ = fillers_.follows(id);
        if (!whole) shown.push_back(decided_);
        decided_++;
    }
    return shown;
}

}  // namespace chibi_asr_v2
