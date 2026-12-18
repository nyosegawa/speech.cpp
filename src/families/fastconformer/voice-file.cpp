#include "voice-file.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>

#include "error.h"
#include "gguf.h"
#include "layout.h"
#include "resample.h"
#include "wav.h"

namespace fastconformer {

namespace {

constexpr uint32_t kVoiceLayout = 1;
constexpr const char * kVoiceLayoutRequires = "0.20.0";
/**
 * How far from 1 the length of a voiceprint may be: Haas-ASR's _validate_unit_rows() refuses a voiceprint whose norm
 * is further from 1 than this.
 */
constexpr double kUnitTolerance = 1e-3;
const Storage kF32 = float32_storage();

void require(bool condition, const ModelFile & m, const std::string & what) {
    if (!condition) throw Error(Fault::File, m.path() + ": " + what + "; " + m.remedy());
}

}  // namespace

Layout voice_layout(const ModelFile & model) {
    return {kVoiceArchitecture, kVoiceLayout, "make it again from its WAVE files with speech voice MODEL ENROLLMENT.wav VOICE.gguf",
            [&model](const ModelFile & m) {
                const std::string own = model.str("fastconformer.speaker.sha256"), made = m.str("fastconformer-voice.speaker_sha256");
                require(made.size() == 64, m, "fastconformer-voice.speaker_sha256 is not a SHA-256 in hexadecimal");
                if (made != own) {
                    throw Error(Fault::InvalidArgument, m.path() + " was made with the speaker network of SHA-256 " + made + ", and " +
                                                            model.str("general.name") + " has the speaker network " + own +
                                                            "; make the voice again from its WAVE files with this model");
                }
                const std::vector<float> seconds = m.f32_array("fastconformer-voice.enrollment_seconds");
                require(!seconds.empty() && std::all_of(seconds.begin(), seconds.end(), [](float s) { return s > 0 && std::isfinite(s); }), m,
                        "fastconformer-voice.enrollment_seconds gives no recording or one without a length");
                return std::vector<TensorSpec>{{"voiceprint", {model.width("spk.out.weight", 1)}, kF32}};
            }};
}

std::vector<float> voiceprint_of_recording(const ModelFile & model, const Speaker & speaker, const std::vector<float> & mono, int sample_rate,
                                           const std::string & input) {
    const int rate = (int) model.u32("speech.sample_rate");
    const std::vector<float> audio = sample_rate == rate ? mono : Resampler(sample_rate, rate)(mono);
    speaker.check_length(audio.size(), input);
    return speaker.embed(audio);
}

std::vector<float> load_voiceprint(const ModelFile & model, const Speaker & speaker, ggml_backend_t backend, const std::string & path) {
    if (starts_with_riff(path)) {
        const Wav wav = read_wav(path);
        return voiceprint_of_recording(model, speaker, wav.mono(), wav.sample_rate, "path");
    }
    const ModelFile file(path, backend, voice_layout(model));
    ggml_tensor * t = file.tensor("voiceprint");
    std::vector<float> voiceprint((size_t) ggml_nelements(t));
    ggml_backend_tensor_get(t, voiceprint.data(), 0, ggml_nbytes(t));
    double norm = 0;
    for (float x : voiceprint) norm += (double) x * x;
    require(std::isfinite(norm) && std::fabs(std::sqrt(norm) - 1) <= kUnitTolerance, file, "the voiceprint is not of unit length");
    return voiceprint;
}

void make_voice_file(const std::string & model_path, const std::vector<std::string> & wav_paths, const std::string & voice_path,
                     ggml_backend_t backend) {
    // The speaker network reads these tensors and no others.
    const ModelFile model(model_path, backend, layout, [](const std::string & name) { return name.rfind("spk.", 0) == 0; });
    const Speaker speaker(model, backend);
    std::vector<double> sum((size_t) speaker.dim(), 0.0);
    std::vector<float> seconds, voiceprint;
    for (const std::string & path : wav_paths) {
        const Wav wav = naming("references", [&] { return read_wav(path); });
        const std::vector<float> mono = wav.mono();
        voiceprint = voiceprint_of_recording(model, speaker, mono, wav.sample_rate, "references");
        for (size_t i = 0; i < sum.size(); i++) sum[i] += voiceprint[i];
        seconds.push_back((float) ((double) mono.size() / wav.sample_rate));
    }
    if (wav_paths.size() > 1) {
        double norm = 0;
        for (double x : sum) norm += x * x;
        norm = std::sqrt(norm);
        if (!(norm > 0)) {
            throw Error(Fault::InvalidArgument, "the recordings' voiceprints cancel out; give recordings of one speaker", "references");
        }
        for (size_t i = 0; i < sum.size(); i++) voiceprint[i] = (float) (sum[i] / norm);
    }

    const size_t bytes = voiceprint.size() * sizeof(float);
    ggml_init_params params = {ggml_tensor_overhead() + bytes + 64, nullptr, false};
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(ggml_init(params), ggml_free);
    if (!ctx) throw Error(Fault::OutOfMemory, "cannot hold the voiceprint of a voice file in memory");
    ggml_tensor * t = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, (int64_t) voiceprint.size());
    ggml_set_name(t, "voiceprint");
    std::memcpy(t->data, voiceprint.data(), bytes);
    std::unique_ptr<gguf_context, decltype(&gguf_free)> g(gguf_init_empty(), gguf_free);
    gguf_set_val_str(g.get(), "general.architecture", kVoiceArchitecture);
    gguf_set_val_u32(g.get(), "speech.layout", kVoiceLayout);
    gguf_set_val_str(g.get(), "speech.requires", kVoiceLayoutRequires);
    gguf_set_val_str(g.get(), "fastconformer-voice.speaker_sha256", model.str("fastconformer.speaker.sha256").c_str());
    gguf_set_arr_data(g.get(), "fastconformer-voice.enrollment_seconds", GGUF_TYPE_FLOAT32, seconds.data(), seconds.size());
    gguf_add_tensor(g.get(), t);
    naming("voice_path", [&] {
        if (!gguf_write_to_file(g.get(), voice_path.c_str(), false)) {
            throw Error(Fault::Io, "cannot write " + voice_path + "; check that its folder exists and is writable");
        }
    });
}

}  // namespace fastconformer
