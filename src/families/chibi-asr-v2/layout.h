#pragma once

#include "model-file.h"

namespace chibi_asr_v2 {

/**
 * Layout 1 of a chibi-asr-v2 model file, which reference/chibi-asr-v2/convert.py writes from the released checkpoint: the
 * log-mel's window, filters and normalization, the convolutions and the Zipformer2 stacks of the encoder with its output's
 * downsampling and projection, the stateless decoder and the joiner, the vocabulary, every key of chibi-asr-v2.* and
 * speech.* that the family reads, and the tensors the keys call for.
 */
extern const Layout layout;

}  // namespace chibi_asr_v2
