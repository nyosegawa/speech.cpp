#include "stream.h"

#include <algorithm>

#include "error.h"
#include "utf8.h"

namespace zonos3 {

AudioSpan::AudioSpan(int limit, const std::vector<Codes> & prefix) {
    if (limit < 1 || limit > 16384 || prefix.size() > (size_t) (16384 - limit))
        throw Error(Fault::OutOfRange, "give a positive ZONOS3-Small frame budget within the context window", "seconds");
    start_ = row_ = (int) prefix.size();
    limit_ = start_ + limit;
    for (int f = std::max(0, start_ - 9); f < start_; ++f) {
        for (int code : prefix[f])
            if (code < 0 || code >= 4096) throw Error(Fault::InvalidArgument, "invalid ZONOS3-Small prefix code", "voice");
        prefix_[f % 10] = prefix[f];
    }
}

Controls AudioSpan::controls() const {
    Controls ctl{};
    ctl.force.fill(-1);
    for (int c = 0; c < 10; ++c) {
        const int f = row_ - c;
        if (f >= 0 && f < start_) ctl.force[c] = prefix_[f % 10][c];
        else ctl.allow_end[c] = f >= std::max(1, start_);
    }
    if (end_ < 0 && row_ == limit_) ctl.force[0] = 4096;
    return ctl;
}

std::optional<Codes> AudioSpan::push(const Codes & row) {
    if (complete()) throw Error(Fault::InvalidArgument, "cannot sample a finished ZONOS3-Small audio span");
    int last = -1;
    for (int c = 0; c < 10; ++c) {
        if (row[c] < 0 || row[c] > 4097) throw Error(Fault::OutOfRange, "invalid sampled ZONOS3-Small audio code");
        if (row[c] == 4096) last = c;
    }
    if (end_ < 0 && last >= 0) {
        end_ = std::max(0, row_ - last);
        limited_ = row_ == limit_ && last == 0;
    }
    rows_[row_ % 10] = row;
    const int f = row_++ - 9;
    if (f < start_ || (end_ >= 0 && f >= end_)) return std::nullopt;
    Codes frame;
    for (int c = 0; c < 10; ++c) frame[c] = std::min(rows_[(f + c) % 10][c], 4095);
    return frame;
}

void LiveTranscript::feed(int frames, bool final) {
    if (state_ != State::Waiting) throw Error(Fault::InvalidArgument, "feed ZONOS3-Small audio only between transcript chunks", "audio");
    if (frames < 1 || frames > 4500) throw Error(Fault::OutOfRange, "give a nonempty ZONOS3-Small chunk up to 300 seconds", "audio");
    if (!first_) pending_.push_back(m_.size("text.more"));
    pending_.push_back(m_.size("text.audio"));
    const int step = m_.size("ref.asr");
    pending_.insert(pending_.end(), (frames + step - 1) / step, m_.size("text.pad"));
    if (final) pending_.push_back(m_.size("text.eot"));
    if (first_) pending_.push_back(m_.size("text.assistant"));
    first_ = false;
    final_ = final;
    left_ = 64 + (12 * frames + 14) / 15;
    state_ = State::Sampling;
}

void LiveTranscript::end() {
    if (state_ != State::Waiting) throw Error(Fault::InvalidArgument, "close ZONOS3-Small input between transcript chunks", "audio");
    if (first_) {
        state_ = State::Done;
        return;
    }
    pending_.push_back(m_.size("text.more"));
    pending_.push_back(m_.size("text.eot"));
    left_ = 64;
    final_ = true;
    state_ = State::Sampling;
}

std::string LiveTranscript::push(int id) {
    if (state_ != State::Sampling || !pending_.empty() || !text_.allows(Mask::Stream, id))
        throw Error(Fault::InvalidArgument, "unexpected ZONOS3-Small live transcript token");
    --left_;
    const bool stop = id == m_.size("text.end") || id == m_.size("text.more");
    std::string out;
    if (!stop) {
        out = text_.delta(suffix_, id);
        if (!final_ || left_ > 0) pending_.push_back(id);
        if (left_ > 0) return out;
    }
    if (final_) {
        state_ = stop ? State::Done : State::Limit;
        out += replace_invalid_utf8(std::exchange(suffix_, {}));
    } else state_ = State::Waiting;
    return out;
}

}  // namespace zonos3
