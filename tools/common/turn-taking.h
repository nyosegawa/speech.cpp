#pragma once

#include <functional>
#include <string>

#include "speech.h"
#include "wav.h"

/** One prediction, including both speakers' four bins, as a JSON object. */
std::string turn_frame_json(const speech_turn_frame & frame);

/** Checks that the WAVE files give the two channels of one conversation at 16 kHz. */
void check_turn_audio(const Wav & a, const Wav & b);

/** Runs a pair checked by check_turn_audio(), stopping when the receiver returns false. */
speech_status predict_turns(const speech_request * request, const Wav & a, const Wav & b,
                            const std::function<bool(const speech_turn_frame &)> & receive);
