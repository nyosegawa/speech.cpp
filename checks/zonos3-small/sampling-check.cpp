// Compares sampled codes, including forced draws and repetition-window wraparound.
// Usage: zonos3-small-sampling-check DUMP
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>

#include "args.h"
#include "npy.h"
#include "zonos3-small/synthesis.h"

int main(int argc, char ** argv) {
    try {
        auto args = utf8_args(argc, argv);
        if (args.size() != 2) {
            std::fprintf(stderr, "usage: zonos3-small-sampling-check DUMP\n");
            return 2;
        }
        const auto dir = std::filesystem::u8path(args[1]);
        const auto logits = read_npy((dir / "logits.npy").u8string()).f32;
        if (logits.empty() || logits.size() % 40980) throw std::runtime_error("invalid sampling logits");
        std::ifstream f(dir / "samples.txt");
        int count = 0, errors = 0;
        zonos3::Sampling s;
        uint64_t seed;
        while (f >> s.temperature >> s.top_k >> s.top_p >> s.penalty >> seed) {
            zonos3::Sampler sampler(s, seed);
            for (size_t i = 0; i < 111; ++i) {
                zonos3::Controls ctl;
                zonos3::Codes want;
                for (auto & v : ctl.force) f >> v;
                for (auto & v : ctl.allow_end) f >> v;
                for (auto & v : want) f >> v;
                if (!f) throw std::runtime_error("incomplete sampling row");
                const auto begin = logits.begin() + (i * 40980) % logits.size();
                auto got = sampler.sample({begin, begin + 40980}, ctl);
                for (int c = 0; c < 10; ++c) {
                    if (got[c] != want[c] && ++errors < 6)
                        std::fprintf(stderr, "row %zu, codebook %d: got %d, expected %d\n", i, c, got[c], want[c]);
                    ++count;
                }
            }
        }
        if (!f.eof() || !count) throw std::runtime_error("cannot read samples.txt");
        std::printf("%d of %d sampled codes differ.\n", errors, count);
        return errors ? 1 : 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
