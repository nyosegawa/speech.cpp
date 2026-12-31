#include "keywords.h"

#include <algorithm>
#include <cstdint>
#include <iterator>

#include "error.h"
#include "unicode.h"
#include "utf8.h"

std::vector<std::string> keywords_of(const RequestValues & values, std::initializer_list<speech_option> unused) {
    std::vector<std::string> keywords;
    const std::string given = values.has(SPEECH_OPT_KEYWORDS) ? values.string(SPEECH_OPT_KEYWORDS) : std::string();
    const std::vector<uint32_t> text = *decode_utf8(given);
    for (auto line = text.begin(); line != text.end();) {
        const auto end = std::find(line, text.end(), (uint32_t) '\n');
        const auto first = std::find_if_not(line, end, python_space);
        const auto last = std::find_if_not(std::make_reverse_iterator(end), std::make_reverse_iterator(first), python_space).base();
        if (first != last) keywords.push_back(encode_utf8(std::vector<uint32_t>(first, last)));
        line = end == text.end() ? end : end + 1;
    }
    if (!keywords.empty()) return keywords;
    if (!given.empty()) {
        throw Error(Fault::InvalidArgument, "the option keywords holds blank lines alone; give a keyword on a line, or \"\" for none",
                    speech_option_name(SPEECH_OPT_KEYWORDS));
    }
    for (speech_option option : unused) {
        if (values.given(option)) {
            throw Error(Fault::InvalidArgument,
                        std::string("the option ") + speech_option_name(option) + " applies only with keywords; leave it out or give keywords",
                        speech_option_name(option));
        }
    }
    return keywords;
}
