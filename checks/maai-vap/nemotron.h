#pragma once

#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

#include "compare.h"
#include "maai-vap/encoder.h"
#include "npy.h"

/** Compares both speakers' projected FastConformer features, from samples alone, before mixing them with Mimi. */
inline bool verify_nemotron(const ModelFile & m, ggml_backend_t backend, const std::string & dump) {
    const auto dir = std::filesystem::u8path(dump);
    const Npy audio = read_npy((dir / "audio.npy").u8string());
    const Npy wanted = read_npy((dir / "nemotron.npy").u8string());
    if (audio.shape.size() != 2 || audio.shape[0] != 2 || audio.f32.empty()) {
        throw std::runtime_error(dump + "/audio.npy must hold two channels of float32 audio");
    }
    const int64_t n = audio.shape[1], step = m.size("maai-vap.frame_samples"), frames = n / step;
    if (wanted.shape != std::vector<int64_t>{frames, 2, m.size("maai-vap.dim")} || wanted.f32.empty()) {
        throw std::runtime_error(dump + "/nemotron.npy must hold two float32 projections per full frame");
    }
    auto enc = maai_vap::make_nemotron(m, backend);
    std::vector<float> actual;
    actual.reserve(wanted.f32.size());
    for (int64_t i = 0; i < frames; ++i) {
        const float * a = audio.f32.data() + i * step;
        const auto projected = enc->step(a, a + n);
        actual.insert(actual.end(), projected.begin(), projected.end());
    }
    const Diff d = compare(actual, wanted.f32);
    print_diff("Nemotron projection", d);
    return actual.size() == wanted.f32.size() && d.snr_db >= 80.0;
}
