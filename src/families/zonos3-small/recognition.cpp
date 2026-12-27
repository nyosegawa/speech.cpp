#include "recognition.h"

#include <algorithm>
#include <cmath>

#include "error.h"

namespace zonos3 {

namespace {

Ids choices_for(const Text & text, Mask mask) {
    Ids ids;
    for (int i = 0; i < 41088; ++i)
        if (text.allows(mask, i)) ids.push_back(i);
    return ids;
}

int greedy(const Ids & choices, const std::vector<float> & logits) {
    int best = choices.front();
    for (int token : choices) {
        if (!std::isfinite(logits[token])) throw Error(Fault::Device, "ZONOS3-Small produced a non-finite text score");
        if (logits[token] > logits[best]) best = token;
    }
    return best;
}

}  // namespace

Transcript transcribe(const ModelFile & m, ggml_backend_t backend, const std::vector<float> & pcm,
                      const std::string & instruction, const std::string & earlier, bool speakers, bool pauses, const std::function<bool()> & stopped) {
    Text text(m);
    const int frames = (int) ((pcm.size() + 2939) / 2940);
    bool shortened = false;
    const auto ids = text.recognition(frames, instruction, earlier, speakers, pauses, false, &shortened);
    if (shortened) throw Error(Fault::OutOfRange, "shorten prompt to fit beside the transcription instructions", "prompt");
    const int budget = 64 + (int) (12 * pcm.size() / 44100);
    Backbone net(m, backend, (int) ids.size() + budget);
    Input input(m, backend);
    const auto features = input.compress(Use::Transcription, input.encode(pcm));
    const auto choices = choices_for(text, Mask::Transcript);
    auto logits = net.prompt(ids, features, Head::Text);
    Transcript out{{}, {}, true};
    for (int i = 0; i < budget; ++i) {
        if (stopped && stopped()) return {};
        const int best = greedy(choices, logits);
        if (best == m.size("text.end")) {
            out.limited = false;
            break;
        }
        out.tokens.push_back(best);
        if (i + 1 < budget) logits = net.run({{best}}, {}, Head::Text);
    }
    out.text = text.decode(out.tokens);
    return out;
}

StreamingASR::StreamingASR(const ModelFile & m, ggml_backend_t backend, const std::string & instructions,
                           const std::string & earlier, int chunk_ms)
    : text_(m), program_(m, text_), input_(m, backend), prefix_(text_.recognition(0, instructions, earlier, false, false, true)),
      choices_(choices_for(text_, Mask::Stream)), net_(m, backend, 16384), chunk_((44100LL * chunk_ms + 500) / 1000) {
    if (chunk_ms < 500 || chunk_ms > 10000)
        throw Error(Fault::OutOfRange, "give a ZONOS3-Small chunk of 500 to 10000 ms", "chunk_size_ms");
}

void StreamingASR::feed(size_t count, bool final, const std::function<bool()> & stopped) {
    auto latents = input_.encode({pending_.begin(), pending_.begin() + count});
    pending_.erase(pending_.begin(), pending_.begin() + count);
    program_.feed((int) (latents.size() / 1024), final);
    auto context = input_.compress(Use::Transcription, latents);
    while (program_.state() == State::Sampling) {
        if (stopped && stopped()) return;
        auto rows = program_.take();
        prefix_.insert(prefix_.end(), rows.begin(), rows.end());
        if (prefix_.size() > (size_t) (16384 - net_.position()))
            throw Error(Fault::OutOfRange, "the ZONOS3-Small stream exceeds 16384 rows; start a new transcription", "audio");
        const auto logits = net_.prompt(prefix_, context, Head::Text);
        prefix_.clear();
        context.clear();
        transcript_ += program_.push(greedy(choices_, logits));
    }
}

void StreamingASR::push(const float * samples, size_t count, const std::function<bool()> & stopped) {
    // A final clip must exceed 100 ms. The native server waits for that much audio beyond a chunk.
    const size_t threshold = chunk_ + 4411;
    while (count) {
        if (stopped && stopped()) return;
        const auto take = std::min(count, threshold - pending_.size());
        pending_.insert(pending_.end(), samples, samples + take);
        samples += take;
        count -= take;
        if (pending_.size() == threshold) feed(chunk_, false, stopped);
    }
}

void StreamingASR::end(const std::function<bool()> & stopped) {
    if (pending_.empty()) program_.end();
    else if (pending_.size() <= 4410)
        throw Error(Fault::OutOfRange, "give more than 100 ms of audio to ZONOS3-Small streaming recognition", "audio");
    else feed(pending_.size(), true, stopped);
}

}  // namespace zonos3
