#pragma once

#include "synthesis.h"

namespace zonos3 {

/** Encodes a recording or reads a saved set of speaker references. */
std::vector<Voice> read_voices(const ModelFile & m, ggml_backend_t backend, const std::string & path, bool recording);

/** Saves one to sixteen reference clips with their transcripts and the identity of their wave encoder. */
void write_voices(const ModelFile & m, const std::vector<Voice> & voices, const std::string & path);

}  // namespace zonos3
