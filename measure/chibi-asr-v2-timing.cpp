// Times chibi-asr-v2's encoder and search on the audio of the dumps of reference/chibi-asr-v2/dump.py, and says whether
// each run found the package's tokens, which a file of a quantized type may miss. A search is named as the dump's folder of
// it, "full-beam8" or "stream-beam1-words", or "all" for each one of the dump. One untimed run of each warms the device.
// Each JSON line is one measured run: encoder_ms holds the features and the encoder, search_ms the decoder, the joiner
// and the search, and total_ms the whole recognition, which excludes loading the audio and the model; a stream is given all
// of its audio at once.
//
// The search computes on the CPU's copy of its tensors (cpu) or on the model's device (device).
//
// usage: chibi-asr-v2-timing <model.gguf> <gpu|cpu|device name> <search|all> <cpu|device> <runs> <dump dir>...

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <sstream>
#include <stdexcept>

#include "args.h"
#include "backend.h"
#include "chibi-asr-v2/recognizer.h"
#include "json.h"
#include "npy.h"
#include "reference-dumps.h"

using namespace chibi_asr_v2;

namespace {

using Clock = std::chrono::steady_clock;

double ms(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

/** The request of the search whose dump is `dir`, named "<mode>-beam<width>" or "<mode>-beam<width>-words". */
Request request_of(const Recognizer & recognizer, const std::filesystem::path & dir, DecodeOn on) {
    Request request;
    const std::string name = dir.filename().u8string();
    request.beam = std::stoi(name.substr(name.find("-beam") + 5));
    request.on = on;
    if (std::filesystem::exists(dir / "words.txt")) {
        std::istringstream lines(dump_text(dir / "words.txt"));
        std::vector<std::string> words;
        for (std::string line; std::getline(lines, line);) words.push_back(line);
        request.words = recognizer.words(words, read_npy((dir / "score.npy").u8string()).f32[0]);
    }
    return request;
}

}  // namespace

int main(int argc, char ** argv) {
    const auto args = utf8_args(argc, argv);
    if (args.size() < 7 || (args[4] != "cpu" && args[4] != "device")) {
        std::fprintf(stderr, "usage: %s <model.gguf> <gpu|cpu|device name> <search|all> <cpu|device> <runs> <dump dir>...\n", args[0].c_str());
        return 2;
    }
    try {
        const DecodeOn on = args[4] == "cpu" ? DecodeOn::Cpu : DecodeOn::Device;
        const int runs = std::stoi(args[5]);
        if (runs < 1) throw std::runtime_error("runs must be positive");
        std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> backend(init_backend(args[2]), ggml_backend_free);
        const int threads = default_threads();
        Recognizer recognizer(args[1], backend.get(), threads);
        for (size_t a = 6; a < args.size(); a++) {
            const auto dir = std::filesystem::u8path(args[a]);
            const auto audio = read_npy((dir / "audio.npy").u8string()).f32;
            std::vector<std::filesystem::path> searches;
            if (args[3] != "all") searches.push_back(dir / "search" / args[3]);
            else for (const auto & e : std::filesystem::directory_iterator(dir / "search")) searches.push_back(e.path());
            std::sort(searches.begin(), searches.end());
            for (const auto & search_dir : searches) {
                const std::string name = search_dir.filename().u8string();
                const bool stream = name.rfind("stream", 0) == 0;
                const Request request = request_of(recognizer, search_dir, on);
                const std::vector<int32_t> want = read_npy((search_dir / "ids.npy").u8string()).i32;
                for (int run = -1; run < runs; run++) {
                    double search_ms = 0;
                    const auto start = Clock::now();
                    Search search = recognizer.search(stream ? Context::Stream : Context::Whole, request);
                    const auto advance = [&](const std::vector<float> & rows) {
                        const auto t = Clock::now();
                        search.advance(rows);
                        search_ms += ms(t, Clock::now());
                        return true;
                    };
                    if (stream) {
                        StreamEncoder encoder(recognizer.frontend(), recognizer.encoder(), recognizer.tail_frames(), backend.get());
                        encoder.push(audio.data(), audio.size(), advance);
                        encoder.end(advance);
                    } else {
                        advance(recognizer.encode(audio));
                    }
                    const EmittedTokens found = search.best();
                    const std::string text = recognizer.text(found.ids, true);
                    const double total = ms(start, Clock::now());
                    if (run < 0) continue;
                    std::printf("{\"input\":%s,\"device\":%s,\"search\":%s,\"decode_on\":%s,\"run\":%d,\"audio_seconds\":%.4f,\"total_ms\":%.4f,"
                                "\"encoder_ms\":%.4f,\"search_ms\":%.4f,\"graphs\":%zu,\"tokens\":%zu,\"same_tokens\":%s,\"text\":%s}\n",
                                json_string(dir.filename().u8string()).c_str(), json_string(ggml_backend_name(backend.get())).c_str(),
                                json_string(name).c_str(), json_string(args[4]).c_str(), run, (double) audio.size() / recognizer.sample_rate(), total,
                                total - search_ms, search_ms, search.graphs(), found.ids.size(), found.ids == want ? "true" : "false", json_string(text).c_str());
                    std::fflush(stdout);
                }
            }
        }
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
