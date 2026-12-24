"""Write the parts of kyutai/mimi used by MaAI's two-frame encoder. Called by convert.py."""

import json
from pathlib import Path

import torch
from safetensors import safe_open


def convert(w, obj: dict, root: Path) -> dict[str, torch.Tensor]:
    """Keep SEANet and the encoder transformer up to the nine layer outputs used by VAP."""
    folder = root / "kyutai/mimi"
    conf = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    expected = {
        "sampling_rate": 24000, "audio_channels": 1, "pad_mode": "constant",
        "use_causal_conv": True, "use_conv_shortcut": False, "num_residual_layers": 1,
        "compress": 2, "kernel_size": 7, "residual_kernel_size": 3, "last_kernel_size": 3,
        "hidden_act": "gelu", "normalize": False,
        "num_key_value_heads": conf["num_attention_heads"],
        "hidden_size": conf["head_dim"] * conf["num_attention_heads"],
    }
    for key, value in expected.items():
        if conf[key] != value:
            raise ValueError(f"{folder}/config.json: {key} is {conf[key]}, expected {value}")
    prefix = "maai-vap.mimi."
    for name in ("num_filters", "hidden_size", "num_attention_heads", "num_hidden_layers",
                 "intermediate_size", "sliding_window"):
        w.add_uint32(prefix + name, conf[name])
    for name in ("norm_eps", "rope_theta"):
        w.add_float32(prefix + name, conf[name])
    w.add_array(prefix + "strides", list(reversed(conf["upsampling_ratios"])))
    tensors = {"mimi.resample": obj["assets"]["mimi_resample_kernel"].squeeze(1)}
    for name in ("proj.mimi.weight", "proj.mimi.bias", "layer_logits.mimi"):
        tensors[name] = obj["state_dict"][name]
    # The quantizers, downsampler and decoder operate after the last layer MaAI reads.
    with safe_open(folder / "model.safetensors", framework="pt", device="cpu") as model:
        for name in model.keys():
            if name.startswith("encoder.layers."):
                dest = "mimi.conv." + name.removeprefix("encoder.layers.").replace(".conv.", ".")
            elif name.startswith("encoder_transformer.layers."):
                dest = "mimi.blk." + name.removeprefix("encoder_transformer.layers.")
            else:
                continue
            tensors[dest] = model.get_tensor(name)
    return tensors
