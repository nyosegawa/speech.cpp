#pragma once

#include "model-file.h"

namespace zonos3 {

/** The recognizer uses the same backbone and audio input as the synthesizer. Only the latter needs ZAC. */
extern const Layout asr_layout;
extern const Layout tts_layout;

/** The first layer has dense projections, and only the later layers have routed experts. */
bool is_expert(const std::string & name);

}  // namespace zonos3
