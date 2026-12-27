#pragma once

#include <array>
#include <optional>

#include "text.h"

namespace zonos3 {

using Codes = std::array<int, 10>;

struct Controls {
    Codes force;
    std::array<bool, 10> allow_end;
};

/** Row j contains codebook c of frame j - c. Only the ten most recent rows can contribute to the next frame. */
class AudioSpan {
public:
    explicit AudioSpan(int limit, const std::vector<Codes> & prefix = {});
    /** Gives the forced prefix codes and the codebooks that may end the span at this step. */
    Controls controls() const;
    /** Takes all ten sampled codes, even those outside the span, and returns a completed frame when available. */
    std::optional<Codes> push(const Codes & row);
    bool complete() const { return end_ >= 0 && row_ >= end_ + 10; }
    bool limited() const { return limited_; }

private:
    std::array<Codes, 10> rows_{}, prefix_{};
    int row_, start_, limit_, end_ = -1;
    bool limited_ = false;
};

enum class State { Waiting, Sampling, Done, Limit };

/** The recognizer supplies one chunk when waiting, and feeds the pending rows before drawing another token. */
class LiveTranscript {
public:
    LiveTranscript(const ModelFile & model, const Text & text) : m_(model), text_(text) {}
    /** Adds a compressed clip of the given original frame count to the text column. */
    void feed(int frames, bool final);
    /** Closes the input after the last non-final clip, or finishes immediately for empty input. */
    void end();
    /** Returns the newly completed text and updates the next input rows. */
    std::string push(int id);
    Ids take() { return std::exchange(pending_, {}); }
    State state() const { return state_; }

private:
    const ModelFile & m_;
    const Text & text_;
    State state_ = State::Waiting;
    Ids pending_;
    std::string suffix_;
    bool first_ = true, final_ = false;
    int left_ = 0;
};

}  // namespace zonos3
