"""Convert the frozen FastConformer, streaming state and layer mixture used by MaAI medium+."""

from pathlib import Path

from safetensors.torch import load_file
import torch


def encoder_weights(cfg: dict, root: Path) -> dict[str, torch.Tensor]:
    # MaAI supplies the result of the position projection for every relative distance used by the stream.
    model = load_file(root / cfg["model_id"] / "model.safetensors")
    return {k.removeprefix("encoder."): v for k, v in model.items()
            if k.startswith("encoder.") and not k.endswith(".relative_k_proj.weight")}


def attach_nemotron(obj: dict, root: Path) -> None:
    """Use MaAI's local export mode, which checks the backbone and the VAP weights together."""
    cfg = obj["config"]["nemotron"]
    cfg["torch_weights"] = True
    obj["state_dict"].update({"encoders.nemotron.enc." + k: v for k, v in encoder_weights(cfg, root).items()})


def convert(w, obj: dict, root: Path) -> dict[str, torch.Tensor]:
    cfg = obj["config"]["nemotron"]
    files = cfg["files"]
    state = torch.load(root / files["repo"] / files["state"], map_location="cpu", weights_only=True)
    if cfg["attention_bias"] or cfg["convolution_bias"] or cfg["hidden_act"] != "silu" or cfg["frame_offset"] != 1:
        raise ValueError(f"Unsupported Nemotron block or frame offset in {obj['name']}")
    prefix = "maai-vap.nemotron."
    filters = obj["assets"]["nemotron_mel_filters"].float()
    for key in ("hidden_size", "num_attention_heads", "sliding_window", "conv_kernel_size",
                "subsampling_conv_channels", "subsampling_conv_kernel_size", "subsampling_conv_stride",
                "subsampling_factor", "intermediate_size", "num_hidden_layers", "pre_pad"):
        w.add_uint32(prefix + key, cfg[key])
    w.add_float32(prefix + "input_scale", cfg["input_scale"])
    w.add_float32(prefix + "layer_norm_eps", torch.nn.LayerNorm(cfg["hidden_size"]).eps)
    for key in ("n_fft", "hop_length", "win_length"):
        w.add_uint32(prefix + "frontend." + key, cfg[key])
    w.add_uint32(prefix + "frontend.n_mels", filters.shape[0])
    w.add_float32(prefix + "frontend.preemphasis", cfg["preemphasis"])
    w.add_float32(prefix + "frontend.log_guard", cfg["log_zero_guard"])

    tensors = {k: v for k, v in obj["state_dict"].items() if k.startswith(("layer_logits.nemotron", "proj.nemotron."))}
    tensors["frontend.window"] = torch.hann_window(cfg["win_length"], periodic=False)
    tensors["frontend.filterbank"] = filters

    # The state after the first, silent encoder frame gives the last tap for each subsampler and the last
    # key, value and convolution input for each block. The streaming graph starts at the next encoder frame.
    mask = state["nemotron_init_mask"]
    if mask[-1] != 1 or mask[:-1].count_nonzero():
        raise ValueError("Expected one silent frame in the initial Nemotron attention window")
    for i in range(3):
        tensors[f"nemo.s{i}"] = state[f"nemotron_init_s{i}"][0, :, 0].T.contiguous()
    for i in range(cfg["num_hidden_layers"]):
        p = f"nemo.layers.{i}."
        tensors[p + "relk"] = state["nemotron_relk"][i]
        for key in ("kb", "vb", "cb"):
            tensors[p + key] = state["nemotron_init_" + key][i, 0]

    for name, weight in encoder_weights(cfg, root).items():
        if ".pointwise_conv" in name and name.endswith(".weight"):
            weight = weight.flatten(1)
        elif ".conv.depthwise_conv.weight" in name:
            weight = weight.squeeze(1)
        tensors["nemo." + name] = weight
    return tensors


@torch.inference_mode()
def dump_nemotron(model, audio: torch.Tensor, folder: Path) -> None:
    """Save the projected FastConformer features before the other encoder and ReLU affect them."""
    import numpy as np

    weights = model.layer_logits["nemotron"].softmax(0)
    mixed = model.cores["nemotron"].offline(audio, weights, delay=model.config["input_delay_samples"])
    projected = model.proj["nemotron"](mixed)
    np.save(folder / "nemotron.npy", projected.transpose(0, 1).contiguous().cpu().numpy())
