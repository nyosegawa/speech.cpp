#include "text.h"

#include <algorithm>
#include <cmath>
#include <string_view>

#include "error.h"
#include "unicode.h"
#include "utf8.h"

namespace zonos3 {
namespace {

using Points = std::vector<uint32_t>;

Points points(const std::string & text) {
    auto chars = decode_utf8(text);
    if (!chars) throw Error(Fault::InvalidArgument, "give ZONOS3-Small text in UTF-8", "text");
    return std::move(*chars);
}

bool within(const Ids & ranges, int32_t cp) {
    for (size_t i = 1; i < ranges.size(); i += 2)
        if (cp >= ranges[i - 1] && cp <= ranges[i]) return true;
    return false;
}

std::string span(const Points & s, size_t from, size_t to) {
    return encode_utf8(Points(s.begin() + from, s.begin() + to));
}

bool cjk(uint32_t c) {
    return (c >= 0x3040 && c <= 0x30ff) || (c >= 0x3400 && c <= 0x9fff) ||
           (c >= 0xac00 && c <= 0xd7af) || (c >= 0xf900 && c <= 0xfaff);
}

void append(Ids & dst, const Ids & src) { dst.insert(dst.end(), src.begin(), src.end()); }

}  // namespace

Text::Text(const ModelFile & m)
    : m_(m), bpe_(m, "text"), letters_(m.i32_array("text.new_letters")), numbers_(m.i32_array("text.new_numbers")),
      zeros_(m.i32_array("text.zeros")), edges_(m.f64_array("text.pause_edges")), tags_(m.str_array("text.pause_tags")),
      offset_(m.size("text.offset")), speaker_(m.size("text.speaker")), backchannel_(m.size("text.backchannel")), pause_(m.size("text.pause")) {
    if (m.str_array("text.tokens").size() != 40960 || edges_.size() != 10 || edges_.size() != tags_.size() ||
        !std::is_sorted(edges_.begin(), edges_.end()) || !std::is_sorted(zeros_.begin(), zeros_.end()) ||
        offset_ != 4 || speaker_ != 40975 || backchannel_ != 40996 || pause_ != 41012 ||
        m_.size("ref.asr") > 8 || m_.size("ref.tts") > 8 || m_.size("text.limit") > 16384)
        throw Error(Fault::File, m.path() + ": invalid ZONOS3-Small vocabulary or prompt dimensions; " + m.remedy());
}

// SuperBPE isolates the regex matches and keeps the entire text between them as one piece, including
// spaces between words. Unicode 16 adds letters and numbers to the common Unicode 15 tables.
void Text::plain(Ids & ids, const Points & s, size_t begin, size_t end) const {
    auto number = [&](uint32_t c) { return unicode_number(c) || within(numbers_, c); };
    auto mark = [&](uint32_t c) { return !unicode_space(c) && !number(c) && !unicode_letter(c) && !within(letters_, c); };
    auto emit = [&](size_t a, size_t b) {
        if (a == b) return;
        for (int32_t id : bpe_.bpe(span(s, a, b))) ids.push_back(id + offset_);
    };
    size_t last = begin;
    for (size_t i = begin; i < end;) {
        size_t j = i;
        if (number(s[i])) {
            while (j < end && j - i < 3 && number(s[j])) ++j;
        } else {
            const size_t start = i + (s[i] == ' ');
            if (start + 1 < end && mark(s[start]) && mark(s[start + 1])) {
                j = start + 2;
                while (j < end && mark(s[j])) ++j;
                while (j < end && (s[j] == '\r' || s[j] == '\n' || s[j] == '/')) ++j;
            } else if (s[i] == ' ') {
                while (j < end && s[j] == ' ') ++j;
                if (j < end && !unicode_space(s[j])) --j;
            }
        }
        if (j == i) {
            ++i;
            continue;
        }
        emit(last, i);
        emit(i, j);
        last = i = j;
    }
    emit(last, end);
}

Ids Text::encode(const std::string & text) const {
    const auto s = points(text);
    Ids ids;
    auto digit = [&](size_t i) {
        if (i >= s.size()) return -1;
        const auto it = std::upper_bound(zeros_.begin(), zeros_.end(), (int32_t) s[i]);
        if (it == zeros_.begin()) return -1;
        int value = (int) s[i] - *(it - 1);
        return value < 10 ? value : -1;
    };
    size_t last = 0;
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] != '[' && s[i] != '<') continue;
        size_t j = i;
        auto take = [&](std::string_view word) {
            if (word.size() > s.size() - j || !std::equal(word.begin(), word.end(), s.begin() + j)) return false;
            j += word.size();
            return true;
        };
        int id;
        if (take("<|endoftext|>")) id = offset_;
        else if (take("<|pad|>")) id = offset_ + 1;
        else if (take("[pause:")) {
            if (digit(j) < 0) continue;
            double seconds = 0;
            while (digit(j) >= 0) seconds = std::min(1e12, seconds * 10 + digit(j++));
            if (take(".")) {
                if (digit(j) < 0) continue;
                double fraction = 1;
                while (digit(j) >= 0) seconds += (fraction *= 0.1) * digit(j++);
            }
            take("s");
            if (!take("]")) continue;
            const auto edge = std::upper_bound(edges_.begin(), edges_.end(), seconds + 1e-9);
            if (edge == edges_.begin()) continue;
            id = pause_ + (int) (edge - edges_.begin()) - 1;
        } else {
            if (!take("[")) continue;
            bool back = take("backchannel:");
            if (!take("speaker") || (!take(":") && !take(" ")) || digit(j) < 0) continue;
            int k = digit(j++);
            if (digit(j) >= 0) k = 10 * k + digit(j++);
            if (!take("]") || k < 1 || k > 16) continue;
            id = (back ? backchannel_ : speaker_) + k - 1;
        }
        plain(ids, s, last, i);
        ids.push_back(id);
        last = j;
        i = j - 1;
    }
    plain(ids, s, last, s.size());
    return ids;
}

bool Text::allows(Mask mask, int id) const {
    if ((id >= offset_ + 2 && id < offset_ + 40960) || id == m_.size("text.end")) return true;
    if (mask == Mask::Stream) return id == m_.size("text.more");
    return mask == Mask::Transcript && ((id >= speaker_ && id < speaker_ + 16) ||
            (id >= backchannel_ && id < backchannel_ + 16) || (id >= pause_ && id < pause_ + (int) tags_.size()));
}

std::string Text::delta(std::string & suffix, int id) const {
    if (id >= offset_ && id < offset_ + 40960) {
        suffix += bpe_.token_bytes(id - offset_);
        size_t cut = suffix.size();
        for (size_t n = 1; n <= std::min<size_t>(4, suffix.size()); ++n) {
            const auto c = (unsigned char) suffix[suffix.size() - n];
            if ((c & 0xc0) == 0x80) continue;
            const size_t need = (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 1;
            if (need > n) cut -= n;
            break;
        }
        auto out = replace_invalid_utf8(suffix.substr(0, cut));
        suffix.erase(0, cut);
        return out;
    }
    std::string surface;
    if (id >= speaker_ && id < speaker_ + 16) surface = "[speaker:" + std::to_string(id - speaker_ + 1) + "]";
    else if (id >= backchannel_ && id < backchannel_ + 16) surface = "[backchannel:speaker:" + std::to_string(id - backchannel_ + 1) + "]";
    else if (id >= pause_ && id < pause_ + (int) tags_.size()) surface = tags_[id - pause_];
    else return {};
    return replace_invalid_utf8(std::exchange(suffix, {})) + surface;
}

std::string Text::decode(const Ids & ids) const {
    std::string text, suffix;
    for (int id : ids) text += delta(suffix, id);
    return text + replace_invalid_utf8(suffix);
}

Ids Text::recognition(int frames, const std::string & instruction, const std::string & context, bool speakers, bool pauses, bool live, bool * shortened) const {
    if (shortened) *shortened = false;
    if (live && !context.empty())
        throw Error(Fault::Unsupported, "omit prompt when streaming ZONOS3-Small recognition", "prompt");
    if ((speakers && pauses) || (live && (speakers || pauses)))
        throw Error(Fault::Unsupported, "use speakers or pauses separately and omit both and prompt for live recognition");
    if (live ? frames != 0 : frames < 1 || frames > 4500)
        throw Error(Fault::OutOfRange, "give one recording window of at most 300 seconds, or feed live audio separately", "audio");
    Ids ids{m_.size("text.system"), m_.size("text.asr")};
    if (live) ids.push_back(m_.size("text.stream"));
    if (pauses) ids.push_back(m_.size("text.pauses"));
    const size_t start = ids.size();
    if (speakers) append(ids, encode(" " + m_.str("text.labels")));
    if (!instruction.empty()) append(ids, encode(" " + instruction));
    const int budget = m_.size("text.limit") - (int) (ids.size() - start);
    if (budget < 0) throw Error(Fault::OutOfRange, "shorten the ZONOS3-Small transcription instructions", "instructions");
    if (!context.empty()) {
        const auto format = " " + m_.str("text.earlier");
        const auto slot = format.find("{}");
        if (slot == std::string::npos) throw Error(Fault::File, "text.earlier lacks its context placeholder");
        const auto before = format.substr(0, slot), after = format.substr(slot + 2);
        const int limit = budget - (int) encode(before + after).size() - 2;
        Points s;
        bool space = false;
        for (auto cp : points(context)) {
            if (python_space(cp)) space = !s.empty();
            else {
                if (space) s.push_back(' ');
                s.push_back(cp);
                space = false;
            }
        }
        if (shortened) *shortened = !s.empty();
        // The engine keeps the latest whole words, allowing a cut between CJK characters.
        if (limit > 0) {
            std::vector<size_t> cuts;
            for (size_t i = s.size() > (size_t) limit * 32 ? s.size() - limit * 32 : 0; i < s.size(); ++i)
                if (s[i] != ' ' && (!i || s[i - 1] == ' ' || cjk(s[i]) || cjk(s[i - 1]))) cuts.push_back(i);
            size_t lo = 0, hi = cuts.size();
            while (lo < hi) {
                size_t mid = (lo + hi) / 2;
                if (encode(" " + span(s, cuts[mid], s.size())).size() <= (size_t) limit) hi = mid;
                else lo = mid + 1;
            }
            if (lo < cuts.size()) {
                if (shortened) *shortened = cuts[lo] != 0;
                append(ids, encode(before + span(s, cuts[lo], s.size()) + after));
            }
        }
    }
    ids.push_back(m_.size("text.user"));
    if (!live) {
        const int step = m_.size("ref.asr");
        ids.push_back(m_.size("text.audio"));
        ids.insert(ids.end(), (frames + step - 1) / step, m_.size("text.pad"));
        ids.push_back(m_.size("text.assistant"));
    }
    return ids;
}

namespace {

std::string strip(const std::string & text, bool quotes) {
    const auto s = points(text);
    size_t a = 0, b = s.size();
    auto trim = [&] {
        while (a < b && python_space(s[a])) ++a;
        while (b > a && python_space(s[b - 1])) --b;
    };
    trim();
    if (quotes && a < b) {
        const std::u32string open = U"“„«‹「『‘\"", close = U"”“»›」』’\"";
        const size_t i = open.find(s[a]);
        if (i != std::u32string::npos) {
            ++a;
            if (b > a && s[b - 1] == close[i]) --b;
            trim();
        }
    }
    return span(s, a, b);
}

}  // namespace

SpeechPlan Text::synthesis(const std::string & text, const std::string & instruction,
                           const std::vector<std::pair<int, std::string>> & voices, bool pauses) const {
    if (voices.size() > 16) throw Error(Fault::OutOfRange, "give at most 16 ZONOS3-Small voices", "voice");
    SpeechPlan plan;
    const auto prepared = strip(text, true);
    auto words = encode(prepared);
    if (words.empty()) throw Error(Fault::InvalidArgument, "give ZONOS3-Small text to speak", "text");
    auto is_speaker = [&](int id) { return id >= speaker_ && id < speaker_ + 16; };
    auto base = [&](int id) {
        if (is_speaker(id)) return speaker_;
        if (id >= backchannel_ && id < backchannel_ + 16) return backchannel_;
        return -1;
    };
    // The model assigns the first reference to the first speaker it sees, irrespective of the tag number.
    auto add = [&](size_t k) {
        if (std::find(plan.order.begin(), plan.order.end(), k) == plan.order.end()) plan.order.push_back(k);
    };
    if (voices.size() > 1) {
        for (int id : words) {
            if (base(id) < 0) continue;
            size_t k = id - base(id);
            if (k >= voices.size()) {
                plan.order.clear();
                break;
            }
            add(k);
        }
    }
    for (size_t i = 0; i < voices.size(); ++i) add(i);
    for (int & id : words) {
        if (base(id) < 0) continue;
        const auto it = std::find(plan.order.begin(), plan.order.end(), (size_t) (id - base(id)));
        if (it != plan.order.end()) id = base(id) + (int) (it - plan.order.begin());
    }
    const int step = m_.size("ref.tts"), audio = m_.size("text.audio");
    Ids ids{m_.size("text.system"), m_.size("text.tts")};
    pauses = pauses || std::any_of(words.begin(), words.end(), [&](int id) { return id >= pause_ && id < pause_ + (int) edges_.size(); });
    if (pauses) ids.push_back(m_.size("text.pauses"));
    int total = 0;
    for (size_t i = 0; i < voices.size(); ++i) {
        const auto & [frames, transcript] = voices[plan.order[i]];
        if (frames < 1 || frames > 3600 - total)
            throw Error(Fault::OutOfRange, "give nonempty voice clips totalling at most 240 seconds", "voice");
        total += frames;
        ids.push_back(speaker_ + (int) i);
        if (!transcript.empty()) append(ids, encode(" " + transcript));
        ids.push_back(audio);
        ids.insert(ids.end(), (frames + step - 1) / step, m_.size("text.pad"));
    }
    if (!instruction.empty()) append(ids, encode(" " + instruction));
    const int user = m_.size("text.user");
    auto finish = [&](const std::string & content) {
        ids.push_back(m_.size("text.assistant"));
        ids.push_back(audio);
        plan.turns.push_back(std::move(ids));
        plan.budgets.push_back((int) std::min(9000., std::ceil(15 * (5 + 0.3 * points(content).size()))));
        ids = {m_.size("text.end")};
    };
    if (pauses && std::any_of(words.begin(), words.end(), is_speaker)) {
        for (auto it = words.begin(); it != words.end();) {
            const auto next = std::find_if(it + 1, words.end(), is_speaker);
            const auto content = strip(decode({it + 1, next}), false);
            if (!is_speaker(*it) || content.empty())
                throw Error(Fault::InvalidArgument, "with pauses, start each turn with a speaker tag and give it text", "text");
            ids.push_back(user);
            ids.push_back(*it);
            append(ids, encode(content));
            finish(content);
            it = next;
        }
    } else {
        ids.push_back(user);
        append(ids, words);
        finish(prepared);
    }
    return plan;
}

}  // namespace zonos3
