"""Dump the official whole-clip ZAC decoder in float32.
Usage: uv run codec.py CHECKOUT ARTIFACT OUTPUT [--codes FRAMES.npy]
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from gguf import GGUFWriter

from cpu import kernels
from pins import verify


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("checkout", "artifact", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--codes", type=Path)
    args = parser.parse_args()
    verify(args.checkout, args.artifact, codec=True)
    kernels(args.checkout)
    from zonos3.codec.codec import Decoder, patch_up
    from zonos3.codec.codec_transformer import TRANSFORMER_LAYER_NORM_EPSILON, ROPE_MAX_PERIOD
    from zonos3.codec.codec_layers import CONVNEXT_LAYER_NORM_EPSILON
    from zonos3.codec.kernels.codec_decoder_kernels import convnext_stack

    torch.set_num_threads(4)
    dest = args.output
    dest.mkdir(parents=True, exist_ok=True)
    decoder = Decoder.load(args.artifact, "cpu")
    model = decoder.model.float()
    codes = (torch.from_numpy(np.load(args.codes)).int() if args.codes else
             torch.randint(0, 4096, (11, 10), generator=torch.Generator().manual_seed(703), dtype=torch.int32))
    if codes.ndim != 2 or codes.shape[1] != 10 or not len(codes) or not (0 <= codes.min() and codes.max() < 4096):
        raise ValueError("expected nonempty [frames, 10] ZAC codes")
    np.save(dest / "codes.npy", codes.numpy())
    writer = GGUFWriter(dest / "codec.gguf", "zonos3-small-codec")
    writer.add_uint32("speech.layout", 1)
    writer.add_float32("zac.gain", decoder.headroom_gain)
    writer.add_float32("zac.eps", TRANSFORMER_LAYER_NORM_EPSILON)
    writer.add_float32("zac.period", ROPE_MAX_PERIOD)
    writer.add_float32("zac.conv_eps", CONVNEXT_LAYER_NORM_EPSILON)
    for i, stage in enumerate(model.transformer_stages):
        writer.add_uint32(f"zac.stage.{i}.context", stage.spec.context_frames)
    for name, tensor in model.state_dict().items():
        if ".in_proj." in name:
            continue
        name = name.replace("transformer_stages.", "stage.").replace("ffn_input.", "ffn.0.").replace("ffn_output.", "ffn.3.")
        name = name.replace("quantizer.semantic_quantizer.", "vq.0.").replace("quantizer.semantic_head.", "sem.")
        for i in range(9):
            name = name.replace(f"quantizer.residual_quantizers.{i}.", f"vq.{i + 1}.")
        writer.add_tensor("zac." + name, tensor.squeeze().contiguous().numpy())
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    x = model.quantizer.decode(codes.T[None].long())
    np.save(dest / "latent.npy", x[0].T.contiguous().numpy())
    for i, stage in enumerate(model.transformer_stages):
        x = stage(patch_up(x, 2) if i else x)
        np.save(dest / f"stage-{i}.npy", x[0].T.contiguous().numpy())
    frames = convnext_stack(model.head.blocks, x)
    np.save(dest / "head.npy", frames[0].contiguous().numpy())
    pcm = model.synthesize(x) * decoder.headroom_gain
    np.save(dest / "pcm.npy", pcm[0].numpy())
    print(len(codes), pcm.shape, pcm.abs().max().item())


if __name__ == "__main__":
    main()
