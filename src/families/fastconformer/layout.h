#pragma once

#include "model-file.h"

namespace fastconformer {

/**
 * Layout 8 of a FastConformer model file, which reference/fastconformer/convert.py writes: the frontend's window and
 * filterbank, the silence heard around the audio, the subsampling, the conformer layers, the prediction network and
 * the joint of a NeMo checkpoint with the settings of the decoding transcribe() runs, for RNN-T also the limit of
 * greedy decoding, the SentencePiece pieces, the speaker network of a model that follows a speaker with its SHA-256 and
 * the FiLM of focus mode, every key of fastconformer.* and speech.* that the family reads, and the tensors the keys call
 * for. A file of an earlier layout is brought up to layout 8 as it is read.
 */
extern const Layout layout;

}  // namespace fastconformer
