#pragma once

#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

#include "fastconformer/recognizer.h"
#include "json-reader.h"
#include "npy.h"

/**
 * The index in the recognizer's modes() of the transcript mode a dump of reference/fastconformer/dump.py was decoded
 * in, which its meta.json names, or 0 where it names none (a model without modes, or a dump from before modes).
 */
inline int dump_mode(const fastconformer::Recognizer & recognizer, const std::filesystem::path & dump) {
    std::ifstream f(dump / "meta.json", std::ios::binary);
    if (!f) throw std::runtime_error("cannot read " + (dump / "meta.json").u8string());
    const JsonValue meta = parse_json(std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>()));
    const JsonValue * mode = meta.member("mode");
    if (!mode || mode->kind == JsonValue::Kind::Null) return 0;
    const auto & modes = recognizer.modes();
    for (size_t i = 0; i < modes.size(); i++) {
        if (modes[i] == mode->text) return (int) i;
    }
    throw std::runtime_error(dump.u8string() + " was decoded in the transcript mode " + mode->text + ", which the model file lacks");
}

/**
 * The voiceprint a dump of reference/fastconformer/dump.py --speaker followed in focus mode, its voiceprint.npy, or none
 * for a dump of the model without a speaker.
 */
inline std::vector<float> dump_voiceprint(const std::filesystem::path & dump) {
    const std::filesystem::path file = dump / "voiceprint.npy";
    return std::filesystem::exists(file) ? read_npy(file.u8string()).f32 : std::vector<float>();
}
