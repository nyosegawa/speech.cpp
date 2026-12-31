#pragma once

#include "model-file.h"

namespace kanaria {

/**
 * Layout 2 of a Kanaria model file, which reference/kanaria/convert.py writes from the ONNX models: the Kaldi
 * filterbank's window and mel filters, the silence around an utterance, the encoder's frontend, stacks, output
 * downsampling, ModernBERT branch and projection, the stateless decoder and the joiner, the vocabulary, every key of
 * kanaria.* and speech.* that the family reads, and the tensors the keys call for.
 */
extern const Layout layout;

}  // namespace kanaria
