// Checks what chibi-asr-v2 makes of a text's fillers against the package on the texts of the dump spelled/ of
// reference/chibi-asr-v2/dump.py, whose fillers are spelled in characters or tokens of their own: the text without fillers
// of every beginning of each; and, with the same tokens one at a time, the text no later token changes, which must be the
// start of the package's text of that beginning and of every longer one, and may lack the end of the former only where the
// rest of a filler would take that end out of the text.
// The dump is that of the model, in <reference out dir>/<its general.name>/.
//
// usage: chibi-asr-v2-fillers-check <model.gguf> <reference out dir>

#include <algorithm>
#include <cstdio>
#include <sstream>
#include <string>
#include <vector>

#include "args.h"
#include "backend.h"
#include "chibi-asr-v2/fillers.h"
#include "chibi-asr-v2/layout.h"
#include "chibi-asr-v2/words.h"
#include "npy.h"
#include "reference-dumps.h"

using namespace chibi_asr_v2;

namespace {

/** Whether `text` begins with `first`. */
bool begins(const std::string & text, const std::string & first) {
    return text.compare(0, first.size(), first) == 0;
}

}  // namespace

int main(int argc, char ** argv) {
    const std::vector<std::string> args = utf8_args(argc, argv);
    if (args.size() < 3) {
        std::fprintf(stderr, "usage: %s <model.gguf> <reference out dir>\n", args[0].c_str());
        return 2;
    }
    try {
        start_ggml();
        // The fillers are the host's; the backend only holds the file's tensors.
        ggml_backend_t backend = init_backend("cpu");
        int wrong = 0;
        {
            const ModelFile model(args[1], backend, layout);
            const std::vector<std::string> tokens = model.str_array("chibi-asr-v2.tokenizer.tokens");
            const Fillers fillers(model, tokens);
            std::vector<std::string> spelled;
            for (int32_t id : model.i32_array("chibi-asr-v2.tokenizer.fillers")) spelled.push_back(tokens[(size_t) id]);
            const auto dir = std::filesystem::u8path(args[2]) / std::filesystem::u8path(model.str("general.name")) / "spelled";
            const std::vector<int32_t> ids = read_npy((dir / "ids.npy").u8string()).i32, ends = read_npy((dir / "ends.npy").u8string()).i32;
            std::vector<std::string> clean;
            std::istringstream lines(dump_text(dir / "clean.txt"));
            for (std::string line; std::getline(lines, line);) clean.push_back(line);
            if (clean.size() != ends.size()) throw std::runtime_error(dir.u8string() + " does not hold a text for each of its beginnings");

            const auto texts = [&](const std::vector<int32_t> & of, const std::vector<size_t> & places) {
                std::string text;
                for (size_t i : places) text += tokens[(size_t) of[i]];
                return text;
            };
            size_t texts_read = 0;
            for (size_t first = 0, last = 0; first < ends.size(); first = last, texts_read++) {
                // The beginnings of one text, each a token longer than the one before.
                const auto beginning = [&](size_t b) { return std::vector<int32_t>(ids.begin() + (b ? ends[b - 1] : 0), ids.begin() + ends[b]); };
                for (last = first + 1; last < ends.size() && beginning(last).size() > 1;) last++;
                ShownTokens stream(fillers, false);
                std::string settled;
                for (size_t b = first; b < last; b++) {
                    const std::vector<int32_t> so_far = beginning(b);
                    const std::string whole = texts(so_far, ShownTokens(fillers, false).take(so_far, true));
                    settled += texts(so_far, stream.take(so_far, false));
                    const bool same = whole == clean[b];
                    const bool stays = std::all_of(clean.begin() + (ptrdiff_t) b, clean.begin() + (ptrdiff_t) last, [&](const std::string & t) { return begins(t, settled); });
                    const std::string waiting = stays ? clean[b].substr(settled.size()) : "";
                    const bool needed = waiting.empty() || std::any_of(spelled.begin(), spelled.end(), [&](const std::string & f) {
                        if (f == waiting || !begins(f, waiting)) return false;
                        std::vector<int32_t> finished = so_far;
                        for (int32_t id : word_tokens(f.substr(waiting.size()), tokens)) finished.push_back(id);
                        return texts(finished, ShownTokens(fillers, false).take(finished, true)) == settled;
                    });
                    if (same && stays && needed) continue;
                    std::printf("  got %s, settled %s, want %s%s%s%s\n", whole.c_str(), settled.c_str(), clean[b].c_str(), same ? "" : ": the text DIFFERS",
                                stays ? "" : ": the settled text changes", needed ? "" : ": the end waits where no filler can stand");
                    wrong++;
                }
            }
            std::printf("%zu texts with spelled fillers, %zu beginnings: %zu with the package's text, which only grows as it settles\n", texts_read, ends.size(),
                        ends.size() - (size_t) wrong);
        }
        ggml_backend_free(backend);
        return wrong ? 1 : 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
