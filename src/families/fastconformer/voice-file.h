#pragma once

#include <string>
#include <vector>

#include "model-file.h"
#include "speaker.h"

namespace fastconformer {

/** The general.architecture of a FastConformer voice file, the voiceprint of a speaker that focus mode follows. */
constexpr const char * kVoiceArchitecture = "fastconformer-voice";

/**
 * Layout 1 of a voice file, which make_voice_file() writes for `model`, a model that follows a speaker: the key
 * fastconformer-voice.speaker_sha256, which must be the model's fastconformer.speaker.sha256, the key
 * fastconformer-voice.enrollment_seconds, the length of each recording it was made of, and the tensor voiceprint,
 * [embedding], of unit length.
 */
Layout voice_layout(const ModelFile & model);

/**
 * The voiceprint of a recording, mono or mixed to mono, at any rate: resampled to the model's rate and embedded by
 * `speaker`. A recording shorter or longer than the speaker network takes is refused, naming `input`.
 */
std::vector<float> voiceprint_of_recording(const ModelFile & model, const Speaker & speaker, const std::vector<float> & mono, int sample_rate,
                                           const std::string & input);

/** The voiceprint a voice file holds, read with voice_layout(), or that of a WAVE file. */
std::vector<float> load_voiceprint(const ModelFile & model, const Speaker & speaker, ggml_backend_t backend, const std::string & path);

/**
 * Writes the voiceprint of the WAVE files `wav_paths`, recordings of one speaker alone, to a voice file at
 * `voice_path`, for the model at `model_path`, which refuses voice files unless it follows a speaker. The voiceprint of
 * several recordings is the mean of theirs brought to unit length again, as Haas-ASR's embed_speaker() says to combine
 * them.
 */
void make_voice_file(const std::string & model_path, const std::vector<std::string> & wav_paths, const std::string & voice_path,
                     ggml_backend_t backend);

}  // namespace fastconformer
