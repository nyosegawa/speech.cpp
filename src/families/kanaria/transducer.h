#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "stateless-transducer.h"

namespace kanaria {

using Context = StatelessContext;

/** The tokens a decoding emitted, in order, with the encoder frames it emitted them on. */
struct Decoding {
    std::vector<int32_t> ids;
    std::vector<int64_t> frames;
    /** The graphs the decoding computed, each a round trip to the backend. */
    size_t graphs = 0;
    /** The beam search's score of the hypothesis, its log-probability; 0 for greedy decoding. */
    float score = 0;
};

/** The decodings of the transducer's logits by the steps of `steps`, on the backend that computes them. */
class Decoder {
public:
    Decoder(StatelessSteps & steps, int beam_size);

    /** The model card's greedy decoding of `encoded` ([T, joint width] row-major) from the initial context. */
    Decoding greedy(const std::vector<float> & encoded, const DecodingProgress & progress = {});

    /**
     * Parapper's modified beam search with Kanaria's configuration (StatelessRnntBeamConfig::model_reference() with
     * Kanaria's initial context, crates/parapper-models/src/asr/decoder/rnnt/beam.rs), the best hypothesis of a beam of
     * kanaria.decoder.beam_size: at each frame every hypothesis either hears the blank or emits one of its beam_size
     * best tokens; a hypothesis whose tokens another emits on the frame takes that path's probability too (log-add-exp),
     * keeping the better path's frames; of the hypotheses with the same number of tokens and the same last two the best
     * alone is kept, and the beam_size best by log-probability go on. At the end the best per token, counting the two
     * tokens of the initial context, is the result.
     */
    Decoding beam(const std::vector<float> & encoded, const DecodingProgress & progress = {});

private:
    StatelessSteps & steps_;
    int beam_size_;
};

}  // namespace kanaria
