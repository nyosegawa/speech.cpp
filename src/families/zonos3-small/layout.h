#pragma once

#include "model-file.h"

namespace zonos3 {

/** The recognizer uses the same backbone and audio input as the synthesizer. Only the latter needs ZAC. */
extern const Layout asr_layout;
extern const Layout tts_layout;

}  // namespace zonos3
