// Compares SuperBPE, transcript surfaces and the text column of speech prompts with the native engine.
// Usage: zonos3-small-text-check DUMP
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>

#include "args.h"
#include "error.h"
#include "zonos3-small/stream.h"

namespace {

std::string unhex(const std::string & hex) {
    std::string s;
    if (hex.size() % 2) throw std::runtime_error("odd hex length in reference");
    for (size_t i = 0; i < hex.size(); i += 2) s += (char) std::stoi(hex.substr(i, 2), nullptr, 16);
    return s;
}

std::vector<std::string> fields(const std::string & line, char delimiter) {
    std::vector<std::string> result;
    size_t start = 0;
    while (true) {
        size_t pos = line.find(delimiter, start);
        result.push_back(line.substr(start, pos - start));
        if (pos == std::string::npos) return result;
        start = pos + 1;
    }
}

zonos3::Ids parse(const std::string & s) {
    zonos3::Ids out;
    if (!s.empty() && s != "-") for (auto & item : fields(s, ',')) out.push_back(std::stoi(item));
    return out;
}

void check_streams(const std::filesystem::path & dir, const ModelFile & model, const zonos3::Text & text) {
    using namespace zonos3;
    std::ifstream masks(dir / "masks.txt");
    for (Mask mask : {Mask::Plain, Mask::Transcript, Mask::Stream}) {
        std::string expected;
        if (!(masks >> expected) || expected.size() != (size_t) model.size("text.pad")) throw std::runtime_error("invalid mask dump");
        for (size_t i = 0; i < expected.size(); ++i)
            if (text.allows(mask, (int) i) != (expected[i] == '1')) throw std::runtime_error("mask differs at " + std::to_string(i));
    }

    std::string line;
    int count = 0;
    std::ifstream spans(dir / "spans.txt");
    std::optional<AudioSpan> span;
    while (std::getline(spans, line)) {
        auto col = fields(line, ' ');
        if (col.at(0) == "begin") {
            auto flat = parse(col.at(2));
            if (flat.size() % 10) throw std::runtime_error("incomplete prefix frame");
            std::vector<Codes> prefix(flat.size() / 10);
            for (size_t i = 0; i < flat.size(); ++i) prefix[i / 10][i % 10] = flat[i];
            span.emplace(std::stoi(col.at(1)), prefix);
            continue;
        }
        ++count;
        const auto ctl = span.value().controls();
        auto codes = parse(col.at(3));
        if (codes.size() != 10) throw std::runtime_error("invalid audio row");
        Codes row;
        std::copy(codes.begin(), codes.end(), row.begin());
        auto frame = span->push(row);
        if (Ids(ctl.force.begin(), ctl.force.end()) != parse(col.at(1)) ||
            Ids(ctl.allow_end.begin(), ctl.allow_end.end()) != parse(col.at(2)) ||
            (frame ? Ids(frame->begin(), frame->end()) : Ids{}) != parse(col.at(4)) ||
            span->complete() != (col.at(5) == "1") || span->limited() != (col.at(6) == "1"))
            throw std::runtime_error("delayed codes differ at step " + std::to_string(count));
    }
    if (!spans.eof() || !count) throw std::runtime_error("cannot read spans.txt");
    std::printf("All three masks and %d audio rows match.\n", count);

    std::ifstream live(dir / "live.txt");
    count = 0;
    std::optional<LiveTranscript> transcript;
    while (std::getline(live, line)) {
        auto col = fields(line, ' ');
        if (col.at(0) == "begin") {
            transcript.emplace(model, text);
            continue;
        }
        ++count;
        auto & stream = transcript.value();
        const int value = std::stoi(col.at(1));
        std::string out;
        if (col[0] == "feed" || col[0] == "final") stream.feed(value, col[0] == "final");
        else if (col[0] == "end") stream.end();
        else out = stream.push(value);
        const auto state = stream.state();
        const auto mode = state == State::Waiting ? "wait" : state == State::Done ? "done" : state == State::Limit ? "limit" : "text";
        if (mode != col.at(2) || (state == State::Sampling ? stream.take() : Ids{}) != parse(col.at(3)) ||
            out != (col.at(4) == "-" ? "" : unhex(col[4])))
            throw std::runtime_error("stream differs at event " + std::to_string(count));
    }
    if (!live.eof() || !count) throw std::runtime_error("cannot read live.txt");
    std::printf("All %d live transcript events match.\n", count);
}

}  // namespace

int main(int argc, char ** argv) {
    try {
        const auto args = utf8_args(argc, argv);
        if (args.size() != 2) {
            std::fprintf(stderr, "usage: zonos3-small-text-check DUMP\n");
            return 2;
        }
        const auto dir = std::filesystem::u8path(args[1]);
        const Layout layout = {"zonos3-small-text", 1, "run reference/zonos3-small/text.py again", [](const ModelFile &) { return std::vector<TensorSpec>{}; }};
        const ModelFile model((dir / "text.gguf").u8string(), layout);
        const zonos3::Text tokenizer(model);
        check_streams(dir, model, tokenizer);
        bool shortened = false;
        tokenizer.recognition(15, "", std::string(2000, '1'), false, false, false, &shortened);
        if (!shortened) throw std::runtime_error("an overlong prompt would lose words without warning");
        tokenizer.recognition(15, "", "a short phrase", false, false, false, &shortened);
        if (shortened) throw std::runtime_error("a short prompt would be rejected");
        int errors = 0;
        for (bool prompt : {false, true}) {
            const auto name = prompt ? "prompt.tsv" : "text.tsv";
            std::ifstream f(dir / name);
            std::string line;
            int count = 0;
            while (std::getline(f, line)) {
                ++count;
                const auto cols = fields(line, '\t');
                bool matches;
                if (prompt) {
                    if (cols.size() != 8) throw std::runtime_error("invalid prompt case");
                    const int frames = std::stoi(cols[4]);
                    const bool pauses = cols[6] == "1";
                    const auto instruction = unhex(cols[2]), context = unhex(cols[3]);
                    zonos3::Ids got;
                    if (cols[0] == "tts") {
                        std::vector<std::pair<int, std::string>> voices;
                        if (frames) voices.emplace_back(frames, context);
                        if (cols[5] == "1") voices.emplace_back(frames + 3, "Second voice.");
                        const auto plan = tokenizer.synthesis(unhex(cols[1]), instruction, voices, pauses);
                        for (const auto & turn : plan.turns) got.insert(got.end(), turn.begin(), turn.end());
                    } else {
                        got = tokenizer.recognition(frames, instruction, context, cols[5] == "1", pauses, cols[0] == "stream");
                    }
                    const auto want = parse(cols[7]);
                    matches = got == want;
                    if (!matches) {
                        const auto mismatch = std::mismatch(got.begin(), got.end(), want.begin(), want.end());
                        std::fprintf(stderr, "%zu rows, expected %zu, first difference at %td (%d vs %d)\n",
                                     got.size(), want.size(), mismatch.first - got.begin(),
                                     mismatch.first == got.end() ? -1 : *mismatch.first,
                                     mismatch.second == want.end() ? -1 : *mismatch.second);
                    }
                } else {
                    if (cols.size() != 3) throw std::runtime_error("invalid tokenizer case");
                    const auto ids = parse(cols[1]);
                    matches = tokenizer.encode(unhex(cols[0])) == ids && tokenizer.decode(ids) == unhex(cols[2]);
                }
                if (!matches && ++errors < 10) std::fprintf(stderr, "%s line %d differs\n", name, count);
            }
            if (!count || !f.eof()) throw std::runtime_error(std::string("cannot read cases from ") + name);
            std::printf("%s: %d cases\n", name, count);
        }
        for (bool live : {false, true}) {
            try {
                tokenizer.recognition(live ? 0 : 19, "", "", true, !live, live);
                ++errors;
            } catch (const Error & e) {
                if (e.fault() != Fault::Unsupported) throw;
            }
        }
        std::printf("%d mismatches\n", errors);
        return errors ? 1 : 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
