#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "vocabulary.h"

namespace fastconformer {

/** An operation of difflib.SequenceMatcher.get_opcodes(): what a[i1:i2] is to b[j1:j2]. */
struct Opcode {
    enum class Tag { Equal, Replace, Delete, Insert };
    Tag tag;
    size_t i1, i2, j1, j2;
};

/** A run a[a:a+size] equal to b[b:b+size], of difflib.SequenceMatcher.get_matching_blocks(). */
struct MatchingBlock {
    size_t a, b, size;
};

/**
 * The runs `a` and `b` have in common as difflib.SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks() of
 * CPython 3.11 gives them, in order, joined where they meet, and ended by (len(a), len(b), 0).
 */
std::vector<MatchingBlock> matching_blocks(const std::vector<uint32_t> & a, const std::vector<uint32_t> & b);

/**
 * The operations that turn `a` into `b` as difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes() of CPython
 * 3.11 gives them: the longest run the two have in common, of equally long ones the one that ends first in `a` and then
 * in `b`, then the same on each side of it, the runs joined where they meet.
 */
std::vector<Opcode> opcodes(const std::vector<uint32_t> & a, const std::vector<uint32_t> & b);

/**
 * `boosted`, decoded with the words of `vocabulary` boosted, where it agrees with `plain`, decoded without them, or where
 * it makes a bounded edit that holds a listed word; elsewhere `plain` (guarded() of Haas-ASR's boosting.py). The
 * operations that touch each word found in `boosted`, joined where two words share one, take the boosted text or the
 * plain one whole, so that no word mixes the two, and take the plain one where the edit crosses clause punctuation the
 * boosted text drops, inserts a whole word of more than two characters alone, grows by more than three characters
 * beyond the plain text's length by script, or swallows more than four characters beyond the boosted text's spoken
 * length. So a word the boost wrote without the audio's support goes back to what was read without it, and speech the
 * boost skipped after a word comes back. Both texts are UTF-8.
 */
std::string guarded(const std::string & plain, const std::string & boosted, const Vocabulary & vocabulary);

/**
 * The text of two decodings of the same audio, without and with the words of `vocabulary`, with the words in their
 * written forms (choose() of boosting.py): the plain one where boosting changed nothing or the audio has no `speech`,
 * and otherwise the boosted one, guarded() where `guard` is set.
 */
std::string chosen(const std::string & plain, const std::string & boosted, const Vocabulary & vocabulary, bool guard, bool speech);

/**
 * chosen() for a stream decoded twice as it arrives, whose text settles as it goes and only grows (boosting.StreamGuard).
 * After each step, update() takes both decodings so far and settles the part of each not settled yet up to a point where
 * they agree, by at least three characters after a difference, before any word either may have begun and not finished,
 * before a character still being decoded (U+FFFD), and not inside a word found or a run of Latin or katakana
 * letters, so that no word can later be found across that point. That part is chosen as a whole recording is and never
 * changes; while the decodings disagree, nothing more settles. finish(), at the end of the stream, settles the rest.
 * The texts are UTF-8 and grow by what is decoded after them; the vocabulary outlives the guard.
 */
class StreamGuard {
public:
    StreamGuard(const Vocabulary & vocabulary, bool guard) : vocabulary_(vocabulary), guard_(guard) {}

    /** Settles what can be settled of both decodings so far, with whether the audio heard so far has `speech`. */
    const std::string & update(const std::string & plain, const std::string & boosted, bool speech);

    /** Settles the rest of both final decodings. */
    const std::string & finish(const std::string & plain, const std::string & boosted, bool speech);

    /** The text settled, with the words in their written forms. */
    const std::string & text() const { return text_; }

private:
    const Vocabulary & vocabulary_;
    bool guard_;
    std::string text_;
    /** The characters of each decoding settled. */
    size_t plain_ = 0, boosted_ = 0;
};

/**
 * Whether any frame of `frame` samples of `samples`, the last padded with zeros, has a root mean square of at least
 * `rms`, as has_speech() of boosting.py computes it with NumPy in float32: the squares of a frame summed in the order
 * NumPy sums a row, divided by the frame's length, and the square root compared with `rms`.
 */
bool has_speech(const std::vector<float> & samples, float rms, size_t frame);

}  // namespace fastconformer
