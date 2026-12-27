"""Dump the official Gated DeltaNet, attention, residual mixing, dense FFN and router.
Usage: uv run mixers.py CHECKOUT ARTIFACT OUTPUT
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from gguf import GGUFWriter
from safetensors import safe_open

from pins import verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    verify(args.checkout, args.artifact, dense=True)
    from zonos3 import reference as ref
    from zonos3.config import ModelConfig
    from zonos3.tokenizer import SuperBPE

    torch.set_num_threads(4)
    cfg = ModelConfig.from_params(json.loads((args.artifact / "config.json").read_text())["model"])
    tok = SuperBPE.load(args.artifact / "tokenizer.json")
    dest = args.output
    dest.mkdir(parents=True, exist_ok=True)
    writer = GGUFWriter(dest / "mixers.gguf", "zonos3-small-mixers")
    writer.add_uint32("speech.layout", 1)
    writer.add_float32("lm.eps", cfg.norm_eps)
    writer.add_float32("lm.period", cfg.rope_theta)

    def save(name, tensor):
        np.save(dest / (name + ".npy"), tensor.contiguous().numpy())

    def weight(name, tensor):
        writer.add_tensor(name, tensor.contiguous().numpy())

    with safe_open(args.artifact / "lm_dense.safetensors", framework="pt", device="cpu") as f:
        def get(name):
            return f.get_tensor(name).float()

        ids = tok.chat_text_ids("[speaker:1] 今日はいい天気です。 Hello there.")
        x = get("emb.text")[ids] + get("emb.audio0")[4097] + get("emb.audio1")[4097]
        x = ref._rms(x, cfg.norm_eps)
        save("input", x)
        q = get("queries")
        weight("queries", q)
        zero = {name: get("l0." + name) for name in ref._LAYER_KEYS["gdn"]}
        for name, value in zip(("ssm_in_qkv", "ssm_in_z", "ssm_in_a", "ssm_in_b"),
                               zero["gdn_in"].split([cfg.gdn_conv_dim, cfg.gdn_value_dim,
                                                     cfg.gdn_v_heads, cfg.gdn_v_heads])):
            weight("blk.0." + name, value)
        for name, target in [("conv", "ssm_conv1d"), ("A_log", "ssm_a_log"), ("dt_bias", "ssm_dt_bias"),
                             ("out_weight", "ssm_norm"), ("wo", "ssm_out"), ("attn_norm", "attn_norm"),
                             ("ffn_norm", "ffn_norm")]:
            weight("blk.0." + target, zero[name])
        a, state, tail = ref.gdn_layer(ref._rms(x, cfg.norm_eps, zero["attn_norm"]), zero, cfg)
        save("mixer", a)
        save("state", state)
        save("tail", tail.T)
        mix = ref.attnres_mix(x[None], a, q[1], cfg.norm_eps)
        save("mixed", mix)
        up, down = get("l0.ffn_in"), get("l0.ffn_out")
        weight("blk.0.up", up[0::2])
        weight("blk.0.gate", up[1::2])
        weight("blk.0.down", down)
        ffn = ref.dense_ffn(ref._rms(mix, cfg.norm_eps, zero["ffn_norm"]), up, down)
        save("dense", ffn)
        y = a + ffn
        save("hidden", y)
        # An isolated attention stage uses the same hidden rows as the router, irrespective of the intervening layers.
        y = ref._rms(y, cfg.norm_eps, get("l3.attn_norm"))
        save("normalized", y)
        attn = {name: get("l3." + name) for name in ("attn_in", "temp_abs", "wo")}
        for name, value in attn.items():
            weight("blk.3." + name, value)
        positions = torch.arange(len(y))
        rope = ref.rope_table(cfg.head_dim, len(y), cfg.rope_theta)
        save("attention", ref.attention_layer(y, attn, cfg, positions, rope))
        router = get("l1.ffn_in")[cfg.routed_dim:]
        bias = get("l1.router_bias")
        weight("blk.1.router", router)
        weight("blk.1.bias", bias)
        scores, indices = ref.route(y @ get("l1.ffn_in").T, y, bias, cfg)
        save("scores", scores)
        save("experts", indices.int())

        # Keep the checkpoint's router and projections. Narrow random experts exercise every routing
        # index and the interleaved SwiGLU order without needing all 59 GB of the separate Q8 file.
        rng = torch.Generator().manual_seed(19)
        w13 = torch.randn(256, 128, cfg.routed_dim, generator=rng) / cfg.routed_dim**0.5
        w2 = torch.randn(256, cfg.routed_dim, 64, generator=rng) / 8
        projection = get("l1.ffn_in")
        expansion = get("l1.latent_up")
        weight("blk.1.compress", projection[:cfg.routed_dim])
        weight("blk.1.expand", expansion)
        weight("blk.1.up", w13[:, 0::2])
        weight("blk.1.gate", w13[:, 1::2])
        weight("blk.1.down", w2)
        moe = dict(ffn_in=projection, router_bias=bias, latent_up=expansion, w13=w13, w2=w2)
        save("routed", ref.moe_layer(y, moe, cfg))

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


if __name__ == "__main__":
    main()
