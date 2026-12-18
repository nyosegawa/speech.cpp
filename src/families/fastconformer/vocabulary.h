#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

namespace fastconformer {

/** A word of a custom vocabulary: its written form and the readings kept for it, both cleaned. */
struct VocabularyWord {
    std::string text;
    std::vector<std::string> readings;
};

/** A word a text holds: from the code point `start` to `end` of the text, and the word's written form. */
struct FoundWord {
    size_t start, end;
    std::string text;
};

/**
 * Haas-ASR's default_alpha(): the boosting strength of a vocabulary of `words` words where none is given, `alpha` for at
 * most `alpha_words` words, falling with the logarithm of the words to `least_alpha` at `least_alpha_words` and beyond,
 * rounded half up to `decimals` decimals, in doubles as Python computes it.
 */
struct DefaultAlpha {
    double alpha;
    uint32_t alpha_words;
    double least_alpha;
    uint32_t least_alpha_words;
    uint32_t decimals;

    double operator()(size_t words) const;
};

/**
 * The custom vocabulary of Haas-ASR (haas_asr/vocabulary.py): words to boost while decoding, and how to write them where
 * a transcript holds them, as its Vocabulary does with the Unicode tables of Python 3.10, on texts indexed by code point
 * as Python's strings are.
 *
 * A word has a written form and readings, the spellings the model may write for it. It is boosted in each reading, in
 * katakana too for a reading of kana alone, and in its written form, all in lower case. A transcript holds it wherever
 * one of these, or the katakana of one of kana that holds hiragana, is found, matched without regard to full-width ASCII,
 * case, and spaces between words or where the script changes, but with hiragana and katakana apart, so that a reading
 * in katakana does not match a particle or a verb in hiragana; the longest match wins, and one that starts or ends in a
 * Latin letter or a katakana letter is not matched inside a longer word of that script.
 */
class Vocabulary {
public:
    /**
     * The words of `entries`, each "written form=reading,reading" as Vocabulary.parse() reads them, which also takes the
     * full-width "＝" and the readings separated by "、" or "，", and the boosting strength `alpha`, or where it is none
     * `default_alpha` of the number of words. Written forms and readings are stripped of whitespace and put in NFC, and
     * readings that are empty or the written form are dropped. The entries of one written form make one word, and of two
     * written forms that NFC makes one, the later's readings replace the earlier's. An entry without a written form, or
     * not in UTF-8, is an Error.
     */
    Vocabulary(const std::vector<std::string> & entries, std::optional<float> alpha, const DefaultAlpha & default_alpha);

    /** The words in the order their entries first give them. */
    const std::vector<VocabularyWord> & words() const { return words_; }
    /** The spellings the words are boosted in, each once, in the order of the words. */
    const std::vector<std::string> & spellings() const { return spellings_; }
    float alpha() const { return alpha_; }
    bool empty() const { return words_.empty(); }

    /** The words `text` holds, from its start, each where it was found. */
    std::vector<FoundWord> find(const std::vector<uint32_t> & text) const;

    /** `text` in UTF-8 with every word it holds in its written form. */
    std::string format(const std::string & text) const;

    /**
     * Where a word may have begun at the end of `text` that more text could still complete, or, for a word that ends in
     * a Latin or katakana letter, undo by extending the run it ends: the earliest such position, or the length of `text`
     * (unfinished()). A word found once `text` grows starts there or later.
     */
    size_t unfinished(const std::vector<uint32_t> & text) const;

private:
    /** A spelling as matching compares it: its characters folded and without spaces. */
    struct Form {
        std::vector<uint32_t> chars;
        /** Where a transcript may have whitespace: before the characters at these indices. */
        std::set<size_t> gaps;
        std::string write;
    };

    /** The form of `spelling` for the word written `write` (_form()), whose chars are empty for a spelling of spaces. */
    static Form form(const std::vector<uint32_t> & spelling, const std::string & write);

    /**
     * Where `form` ends if it is read at text[i], whose characters folded are `folded`, or 0 when it is not there
     * (_match()). A form is not read where it would start or end inside a run of Latin letters, or of katakana letters
     * and the prolonged sound marks that extend them.
     */
    static size_t match(const std::vector<uint32_t> & text, const std::vector<uint32_t> & folded, size_t i, const Form & form);

    /**
     * Whether `form` read at text[i] runs to the end of `text`, so that more text decides it: cut off part of the way,
     * or whole but ending in a Latin or katakana letter that a longer word could extend (_open()).
     */
    static bool open(const std::vector<uint32_t> & text, const std::vector<uint32_t> & folded, size_t i, const Form & form);

    std::vector<VocabularyWord> words_;
    std::vector<std::string> spellings_;
    float alpha_;
    /** The forms by their first character, the longest first. */
    std::unordered_map<uint32_t, std::vector<Form>> forms_;
};

/**
 * `pos`, or the start of the Latin or katakana run a cut of `text` at `pos` would split: one between two characters of
 * the same such script, or after one at the end of `text`, which more may follow (word_run_start()). A listed Latin or
 * katakana word is found only at the bounds of its run, so each side of such a cut, read alone, could hold a word the
 * whole text does not.
 */
size_t word_run_start(const std::vector<uint32_t> & text, size_t pos);

/** The spellings the word `text` with the readings `readings` is boosted in (spellings() of vocabulary.py). */
std::vector<std::string> spellings(const std::string & text, const std::vector<std::string> & readings);

}  // namespace fastconformer
