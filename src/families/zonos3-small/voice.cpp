#include "voice.h"

#include <algorithm>
#include <cmath>

#include "error.h"
#include "input.h"
#include "resample.h"
#include "utf8.h"
#include "wav.h"

namespace zonos3 {
namespace {

constexpr const char * architecture = "zonos3-small-voice";

}  // namespace

std::vector<Voice> read_voices(const ModelFile & m, ggml_backend_t backend, const std::string & path, bool recording) {
    if (recording) {
        const auto wav = read_wav(path);
        std::vector<float> pcm;
        try {
            pcm = Resampler(wav.sample_rate, 44100, ResampleFilter::Hann)(wav.mono());
        } catch (const std::invalid_argument & e) {
            throw Error(Fault::InvalidArgument, path + ": " + e.what());
        }
        if (pcm.size() < 44100 || pcm.size() > 44100 * 240)
            throw Error(Fault::OutOfRange, path + ": give a reference between 1 and 240 seconds");
        return {{Input(m, backend).encode(pcm), ""}};
    }
    const Layout layout{architecture, 1, "recreate the voice with speech voice", [](const ModelFile &) { return std::vector<TensorSpec>{}; }};
    ModelFile voice(path, layout);
    if (voice.str("wave.sha256") != m.str("wave.sha256"))
        throw Error(Fault::File, path + ": the voice uses another wave encoder; " + voice.remedy());
    auto frames = voice.i32_array("voice.frames");
    auto transcripts = voice.str_array("voice.transcripts");
    auto values = voice.f32_array("voice.latents");
    auto bad = [&] { throw Error(Fault::File, path + ": invalid ZONOS3-Small voice; " + voice.remedy()); };
    if (frames.empty() || frames.size() > 16 || frames.size() != transcripts.size() ||
        !std::all_of(values.begin(), values.end(), [](float v) { return std::isfinite(v); })) bad();
    std::vector<Voice> out;
    size_t at = 0;
    for (size_t i = 0; i < frames.size(); ++i) {
        if (frames[i] < 15 || frames[i] > 3600 || !decode_utf8(transcripts[i])) bad();
        const size_t end = at + 1024 * frames[i];
        if (end > values.size() || end > 3600 * 1024) bad();
        out.push_back({{values.begin() + at, values.begin() + end}, transcripts[i]});
        at = end;
    }
    if (at != values.size()) bad();
    return out;
}

void write_voices(const ModelFile & m, const std::vector<Voice> & voices, const std::string & path) {
    if (voices.empty() || voices.size() > 16) throw Error(Fault::OutOfRange, "give one to sixteen ZONOS3-Small references", "references");
    std::unique_ptr<gguf_context, decltype(&gguf_free)> file(gguf_init_empty(), gguf_free);
    gguf_set_val_str(file.get(), "general.architecture", architecture);
    gguf_set_val_u32(file.get(), "speech.layout", 1);
    gguf_set_val_str(file.get(), "speech.requires", "0.20.2");
    gguf_set_val_str(file.get(), "wave.sha256", m.str("wave.sha256").c_str());
    std::vector<int32_t> frames;
    std::vector<const char *> transcripts;
    std::vector<float> data;
    for (const auto & v : voices) {
        if (data.size() + v.latents.size() > 3600 * 1024)
            throw Error(Fault::OutOfRange, "give ZONOS3-Small references totalling at most 240 seconds", "references");
        frames.push_back((int) v.latents.size() / 1024);
        transcripts.push_back(v.transcript.c_str());
        data.insert(data.end(), v.latents.begin(), v.latents.end());
    }
    gguf_set_arr_data(file.get(), "voice.frames", GGUF_TYPE_INT32, frames.data(), frames.size());
    gguf_set_arr_str(file.get(), "voice.transcripts", transcripts.data(), transcripts.size());
    gguf_set_arr_data(file.get(), "voice.latents", GGUF_TYPE_FLOAT32, data.data(), data.size());
    if (!gguf_write_to_file(file.get(), path.c_str(), false))
        throw Error(Fault::Io, "cannot write " + path + "; check the destination directory", "voice_path");
}

}  // namespace zonos3
