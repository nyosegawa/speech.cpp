#include "guard.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <unordered_map>

#include "utf8.h"

namespace fastconformer {

namespace {

using Text = std::vector<uint32_t>;

/**
 * difflib.SequenceMatcher (Lib/difflib.py) without junk and with autojunk=False, so that every element of `b` is in
 * b2j and no element is popular.
 */
class SequenceMatcher {
public:
    SequenceMatcher(const Text & a, const Text & b) : a_(a), b_(b) {
        for (size_t j = 0; j < b.size(); j++) b2j_[b[j]].push_back(j);
    }

    /** find_longest_match(alo, ahi, blo, bhi). */
    MatchingBlock longest_match(size_t alo, size_t ahi, size_t blo, size_t bhi) const {
        size_t besti = alo, bestj = blo, bestsize = 0;
        // The dict j2len of the row before, with j2len[j + 1] the length of the run that ends with a[i - 1] and b[j], and
        // that of this row; an index absent from the dict is 0, and each row clears the indices it wrote when it is done.
        std::vector<size_t> j2len(b_.size() + 1, 0), newj2len(b_.size() + 1, 0);
        std::vector<size_t> written, newwritten;
        for (size_t i = alo; i < ahi; i++) {
            const auto indices = b2j_.find(a_[i]);
            if (indices != b2j_.end()) {
                for (size_t j : indices->second) {
                    if (j < blo) continue;
                    if (j >= bhi) break;
                    const size_t k = newj2len[j + 1] = j2len[j] + 1;
                    newwritten.push_back(j + 1);
                    if (k > bestsize) {
                        besti = i - k + 1;
                        bestj = j - k + 1;
                        bestsize = k;
                    }
                }
            }
            for (size_t j : written) j2len[j] = 0;
            std::swap(j2len, newj2len);
            std::swap(written, newwritten);
            newwritten.clear();
        }
        // The extension by equal elements on each side; those by junk, which follow in difflib, never extend without it.
        while (besti > alo && bestj > blo && a_[besti - 1] == b_[bestj - 1]) {
            besti--;
            bestj--;
            bestsize++;
        }
        while (besti + bestsize < ahi && bestj + bestsize < bhi && a_[besti + bestsize] == b_[bestj + bestsize]) bestsize++;
        return {besti, bestj, bestsize};
    }

    /** get_matching_blocks(), ended by (len(a), len(b), 0). */
    std::vector<MatchingBlock> matching_blocks() const {
        const size_t la = a_.size(), lb = b_.size();
        std::vector<std::array<size_t, 4>> queue{{0, la, 0, lb}};
        std::vector<MatchingBlock> blocks;
        while (!queue.empty()) {
            const auto [alo, ahi, blo, bhi] = queue.back();
            queue.pop_back();
            const MatchingBlock x = longest_match(alo, ahi, blo, bhi);
            if (x.size == 0) continue;
            blocks.push_back(x);
            if (alo < x.a && blo < x.b) queue.push_back({alo, x.a, blo, x.b});
            if (x.a + x.size < ahi && x.b + x.size < bhi) queue.push_back({x.a + x.size, ahi, x.b + x.size, bhi});
        }
        std::sort(blocks.begin(), blocks.end(), [](const MatchingBlock & x, const MatchingBlock & y) {
            return std::tie(x.a, x.b, x.size) < std::tie(y.a, y.b, y.size);
        });
        size_t i1 = 0, j1 = 0, k1 = 0;
        std::vector<MatchingBlock> non_adjacent;
        for (const MatchingBlock & m : blocks) {
            if (i1 + k1 == m.a && j1 + k1 == m.b) {
                k1 += m.size;
                continue;
            }
            if (k1) non_adjacent.push_back({i1, j1, k1});
            i1 = m.a;
            j1 = m.b;
            k1 = m.size;
        }
        if (k1) non_adjacent.push_back({i1, j1, k1});
        non_adjacent.push_back({la, lb, 0});
        return non_adjacent;
    }

private:
    const Text & a_;
    const Text & b_;
    std::unordered_map<uint32_t, std::vector<size_t>> b2j_;
};

/**
 * The limits of guarded()'s edits, boosting.py's GUARD_MAX_*: the most characters a boosted edit that inserts a whole
 * word alone may insert, the most it may add beyond the plain text's length by script, and the most characters of the
 * plain text beyond the edit's spoken length it may replace. They are rules of Haas-ASR's guard, which compares two
 * texts whatever model wrote them, and live in the code with its other rules (its punctuation, its lengths by script and
 * the one character a word's spelling may absorb), as the guard always has; the file holds what sets a model's decoding
 * and which audio it boosts.
 */
constexpr int64_t kMaxWholeInsert = 2, kMaxExtraBoost = 3, kMaxExtraPlain = 4;

/** Whether `c` is one of the clause punctuation marks of boosting.py's GUARD_PUNCT, 、。？！?!,. */
bool guard_punct(uint32_t c) {
    switch (c) {
        case 0x3001: case 0x3002: case 0xFF1F: case 0xFF01: case '?': case '!': case ',': case '.': return true;
        default: return false;
    }
}

bool ascii_digit(uint32_t c) { return c >= '0' && c <= '9'; }

/**
 * Whether s[first:last] holds clause punctuation strictly inside it, but for "." or "," between two ASCII digits, as in
 * 1.5 or 1,000 (_has_interior_punct()).
 */
bool interior_punct(const Text & s, size_t first, size_t last) {
    for (size_t i = first + 1; i + 1 < last; i++) {
        if (!guard_punct(s[i])) continue;
        if ((s[i] == '.' || s[i] == ',') && ascii_digit(s[i - 1]) && ascii_digit(s[i + 1])) continue;
        return true;
    }
    return false;
}

/**
 * The length of s[first:last] in kana, estimated by script (_script_len()): 3 for a Latin letter, ASCII or full-width,
 * 2 for a kanji and 1 for any other character.
 */
int64_t script_len(const Text & s, size_t first, size_t last) {
    int64_t n = 0;
    for (size_t i = first; i < last; i++) {
        const uint32_t c = s[i];
        const bool letter = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= 0xFF21 && c <= 0xFF3A) || (c >= 0xFF41 && c <= 0xFF5A);
        n += letter ? 3 : ((c >= 0x3400 && c <= 0x9FFF) || c == 0x3005) ? 2 : 1;
    }
    return n;
}

/** The code points of the longest reading of the word written `text`, or 0 for a word without readings. */
size_t longest_reading(const Vocabulary & vocabulary, const std::string & text) {
    size_t longest = 0;
    for (const VocabularyWord & w : vocabulary.words()) {
        if (w.text != text) continue;
        for (const std::string & r : w.readings) longest = std::max(longest, decode_utf8(r)->size());
    }
    return longest;
}

Text code_points(const std::string & s) {
    std::optional<Text> text = decode_utf8(s);
    if (!text) throw std::invalid_argument("a transcript is not valid UTF-8");
    return *text;
}

/** The sum of `n` floats from `a` as pairwise_sum() of NumPy's loops_utils.h.src adds them. */
float pairwise_sum(const float * a, size_t n) {
    if (n < 8) {
        float res = 0.0f;
        for (size_t i = 0; i < n; i++) res += a[i];
        return res;
    }
    if (n <= 128) {
        // Eight accumulators, each over every eighth value, then joined in pairs and the rest added.
        float r[8];
        for (size_t k = 0; k < 8; k++) r[k] = a[k];
        size_t i = 8;
        for (; i < n - n % 8; i += 8) {
            for (size_t k = 0; k < 8; k++) r[k] += a[i + k];
        }
        float res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; i++) res += a[i];
        return res;
    }
    size_t n2 = n / 2;
    n2 -= n2 % 8;
    return pairwise_sum(a, n2) + pairwise_sum(a + n2, n - n2);
}

}  // namespace

std::vector<MatchingBlock> matching_blocks(const Text & a, const Text & b) { return SequenceMatcher(a, b).matching_blocks(); }

std::vector<Opcode> opcodes(const Text & a, const Text & b) {
    std::vector<Opcode> answer;
    size_t i = 0, j = 0;
    for (const MatchingBlock & m : matching_blocks(a, b)) {
        if (i < m.a && j < m.b) {
            answer.push_back({Opcode::Tag::Replace, i, m.a, j, m.b});
        } else if (i < m.a) {
            answer.push_back({Opcode::Tag::Delete, i, m.a, j, m.b});
        } else if (j < m.b) {
            answer.push_back({Opcode::Tag::Insert, i, m.a, j, m.b});
        }
        i = m.a + m.size;
        j = m.b + m.size;
        if (m.size) answer.push_back({Opcode::Tag::Equal, m.a, i, m.b, j});
    }
    return answer;
}

std::string guarded(const std::string & plain, const std::string & boosted, const Vocabulary & vocabulary) {
    const Text p = code_points(plain), b = code_points(boosted);
    const std::vector<FoundWord> found = vocabulary.find(b);
    const std::vector<Opcode> ops = opcodes(p, b);
    // Each found word's run of operations, from the first to the last that touches it: one that changes or inserts text
    // across it, one that deletes text from inside it, or one that deletes a character at its start or end, which its
    // spelling may absorb ("ハスの" -> "ハース"). Runs that share an operation are joined, in the order they start.
    struct Run {
        size_t lo, hi;
        std::vector<FoundWord> words;
    };
    std::vector<Run> runs;
    for (const FoundWord & w : found) {
        std::optional<size_t> lo;
        size_t hi = 0;
        for (size_t k = 0; k < ops.size(); k++) {
            const Opcode & op = ops[k];
            const bool changed = op.tag == Opcode::Tag::Replace || op.tag == Opcode::Tag::Insert;
            const bool deleted = op.tag == Opcode::Tag::Delete;
            const bool touches = (changed && w.start < op.j2 && w.end > op.j1) || (deleted && w.start < op.j1 && op.j1 < w.end) ||
                                 (deleted && op.i2 - op.i1 <= 1 && (op.j1 == w.start || op.j1 == w.end));
            if (!touches) continue;
            if (!lo) lo = k;
            hi = k;
        }
        if (lo) runs.push_back({*lo, hi, {w}});
    }
    std::stable_sort(runs.begin(), runs.end(), [](const Run & x, const Run & y) { return x.lo < y.lo; });
    std::vector<Run> merged;
    for (Run & r : runs) {
        if (!merged.empty() && r.lo <= merged.back().hi) {
            merged.back().hi = std::max(merged.back().hi, r.hi);
            merged.back().words.insert(merged.back().words.end(), r.words.begin(), r.words.end());
        } else {
            merged.push_back(std::move(r));
        }
    }
    // A run takes the boosted text or the plain one whole, so that no word mixes the two: the boosted one unless it
    // drops clause punctuation from inside the plain text, inserts a whole word of more than kMaxWholeInsert characters
    // where the plain text has none, is longer than the plain text's length by script by more than kMaxExtraBoost, or
    // replaces more than kMaxExtraPlain characters beyond its own spoken length (_spoken_len_budget()): the longest of
    // its length, its length by script, and the sum over its words of the longest of each one's length and readings.
    Text out;
    const auto append = [&out](const Text & from, size_t first, size_t last) {
        out.insert(out.end(), from.begin() + (std::ptrdiff_t) first, from.begin() + (std::ptrdiff_t) last);
    };
    auto next = merged.begin();
    for (size_t k = 0; k < ops.size();) {
        if (next == merged.end() || next->lo != k) {
            const Opcode & op = ops[k++];
            if (op.tag == Opcode::Tag::Equal) {
                append(b, op.j1, op.j2);
            } else {
                append(p, op.i1, op.i2);
            }
            continue;
        }
        const size_t i1 = ops[k].i1, i2 = ops[next->hi].i2, j1 = ops[k].j1, j2 = ops[next->hi].j2;
        const bool boosted_punct = std::any_of(b.begin() + (std::ptrdiff_t) j1, b.begin() + (std::ptrdiff_t) j2, guard_punct);
        const bool cross_punct = interior_punct(p, i1, i2) && !boosted_punct;
        const bool whole_insert = i1 == i2 && (int64_t) (j2 - j1) > kMaxWholeInsert &&
                                  std::any_of(next->words.begin(), next->words.end(), [&](const FoundWord & w) { return w.start >= j1 && w.end <= j2; });
        const bool too_much_boost = (int64_t) (j2 - j1) - script_len(p, i1, i2) > kMaxExtraBoost;
        int64_t readings = 0;
        for (const FoundWord & w : next->words) readings += (int64_t) std::max(w.end - w.start, longest_reading(vocabulary, w.text));
        const int64_t budget = std::max({(int64_t) (j2 - j1), readings, script_len(b, j1, j2)});
        const bool too_much_plain = (int64_t) (i2 - i1) - budget > kMaxExtraPlain;
        if (cross_punct || whole_insert || too_much_boost || too_much_plain) {
            append(p, i1, i2);
        } else {
            append(b, j1, j2);
        }
        k = next->hi + 1;
        ++next;
    }
    return encode_utf8(out);
}

std::string chosen(const std::string & plain, const std::string & boosted, const Vocabulary & vocabulary, bool guard, bool speech) {
    if (boosted == plain || !speech) return vocabulary.format(plain);
    return vocabulary.format(guard ? guarded(plain, boosted, vocabulary) : boosted);
}

namespace {

/**
 * The characters two decodings must share after a difference before StreamGuard cuts there, boosting.py's _AGREED:
 * fewer can agree by chance and pair the wrong parts of them. A rule of Haas-ASR's guard, as kMaxWholeInsert is.
 */
constexpr size_t kAgreed = 3;

/** Where the part of `text` that more decoding could still change begins: a word begun and not finished, or U+FFFD (_open_from()). */
int64_t open_from(const Text & text, const Vocabulary & vocabulary) {
    const auto half = std::find(text.begin(), text.end(), 0xFFFDu);
    return (int64_t) std::min(vocabulary.unfinished(text), (size_t) (half - text.begin()));
}

/**
 * How much of two decodings' unsettled texts StreamGuard settles now, as characters of `plain` and of `boosted`, or none
 * (_settled()). The positions are signed as Python's are: moving a cut back for one decoding can carry it before the
 * start of the run of the other, where it settles nothing.
 */
std::optional<std::pair<size_t, size_t>> settled(const Text & plain, const Text & boosted, const Vocabulary & vocabulary) {
    const Text * texts[2] = {&plain, &boosted};
    int64_t limits[2];
    std::vector<FoundWord> spans[2];
    for (int side = 0; side < 2; side++) {
        limits[side] = open_from(*texts[side], vocabulary);
        spans[side] = vocabulary.find(*texts[side]);
    }
    // `pos`, or earlier: not past the limit, nor inside a word found or a run of Latin or katakana letters.
    const auto before = [&](int64_t pos, int side) {
        pos = std::min(pos, limits[side]);
        while (true) {
            int64_t moved = pos <= 0 ? 0 : (int64_t) word_run_start(*texts[side], (size_t) pos);
            for (const FoundWord & w : spans[side]) {
                if ((int64_t) w.start < moved && moved < (int64_t) w.end) {
                    moved = (int64_t) w.start;
                    break;
                }
            }
            if (moved == pos) return pos;
            pos = moved;
        }
    };
    const std::vector<MatchingBlock> blocks = matching_blocks(plain, boosted);
    // The runs where the two agree, the latest first.
    for (auto block = blocks.rbegin(); block != blocks.rend(); ++block) {
        const int64_t i = (int64_t) block->a, j = (int64_t) block->b;
        if ((i || j) && block->size < kAgreed) continue;
        int64_t end = j + (int64_t) block->size;
        // A cut moved back for one decoding is checked again for the other.
        while (true) {
            const int64_t moved = before(i + before(end, 1) - j, 0) - i + j;
            if (moved == end) break;
            end = moved;
        }
        if (end > j) return std::make_pair((size_t) (i + end - j), (size_t) end);
    }
    return std::nullopt;
}

/** text[from:], as Python slices it: empty where `from` is past its end. */
Text rest(const Text & text, size_t from) {
    return from >= text.size() ? Text() : Text(text.begin() + (std::ptrdiff_t) from, text.end());
}

Text prefix(const Text & text, size_t n) { return Text(text.begin(), text.begin() + (std::ptrdiff_t) n); }

}  // namespace

const std::string & StreamGuard::update(const std::string & plain, const std::string & boosted, bool speech) {
    const Text p = rest(code_points(plain), plain_), b = rest(code_points(boosted), boosted_);
    if (const auto cut = settled(p, b, vocabulary_)) {
        text_ += chosen(encode_utf8(prefix(p, cut->first)), encode_utf8(prefix(b, cut->second)), vocabulary_, guard_, speech);
        plain_ += cut->first;
        boosted_ += cut->second;
    }
    return text_;
}

const std::string & StreamGuard::finish(const std::string & plain, const std::string & boosted, bool speech) {
    const Text p = code_points(plain), b = code_points(boosted);
    text_ += chosen(encode_utf8(rest(p, plain_)), encode_utf8(rest(b, boosted_)), vocabulary_, guard_, speech);
    plain_ = p.size();
    boosted_ = b.size();
    return text_;
}

bool has_speech(const std::vector<float> & samples, float rms, size_t frame) {
    if (frame == 0) throw std::invalid_argument("has_speech() takes frames of at least one sample");
    if (samples.empty()) return false;
    const size_t frames = (samples.size() + frame - 1) / frame;
    std::vector<float> squares(frames * frame, 0.0f);
    for (size_t i = 0; i < samples.size(); i++) squares[i] = samples[i] * samples[i];
    for (size_t f = 0; f < frames; f++) {
        // NumPy divides the float32 sum by the count in float64 and rounds the quotient to float32, which is the float32
        // quotient: rounding twice is harmless for a quotient of two float32 values in a format of 53 >= 2 * 24 + 2 bits.
        const float mean = pairwise_sum(squares.data() + f * frame, frame) / (float) frame;
        if (std::sqrt(mean) >= rms) return true;
    }
    return false;
}

}  // namespace fastconformer
