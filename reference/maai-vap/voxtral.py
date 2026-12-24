"""Stream the Voxtral Realtime and teacher tensors to convert.py without a second copy of the 4B model."""

import json

import torch
from safetensors import safe_open
from transformers.models.voxtral_realtime.modeling_voxtral_realtime import VoxtralRealtimeTimeEmbedding


def convert(w, obj, root):
    cfg = obj["config"]
    folder = root / cfg["base_model"]
    base = json.loads((folder / "config.json").read_text())
    enc, dec = base["audio_config"], base["text_config"]
    key = "maai-vap.voxtral."
    if (base["model_type"] != "voxtral_realtime" or base["downsample_factor"] != 4
            or base["projector_hidden_act"] != "gelu" or enc["activation_function"] != "gelu"
            or cfg["n_fft"] != cfg["win_length"] or cfg["hop_length"] * 8 != 1280):
        raise ValueError("unsupported Voxtral Realtime projector, convolution or STFT settings")
    for name in ("n_fft", "hop_length", "n_left", "lora_r"):
        w.add_uint32(key + name, cfg[name])
    w.add_float32(key + "lora_scale", cfg["lora_alpha"] / cfg["lora_r"])
    w.add_float32(key + "log_max", cfg["global_log_mel_max"])
    w.add_uint32(key + "mel_bins", enc["num_mel_bins"])
    for stack, spec in (("enc", enc), ("dec", dec)):
        prefix = key + stack + "."
        if spec["hidden_act"] != "silu" or spec["rope_parameters"]["rope_type"] != "default":
            raise ValueError(f"unsupported Voxtral {stack} activation or rotary embedding")
        for name in ("num_hidden_layers", "hidden_size", "intermediate_size", "head_dim",
                     "num_attention_heads", "num_key_value_heads", "sliding_window"):
            w.add_uint32(prefix + name, spec[name])
        w.add_float32(prefix + "rms_norm_eps", spec["rms_norm_eps"])
        w.add_float32(prefix + "rope_theta", spec["rope_parameters"]["rope_theta"])

    # The teacher's decoder delay is constant throughout a recording.
    time = VoxtralRealtimeTimeEmbedding(dec["hidden_size"])
    yield "vox.time", time(torch.tensor([cfg["n_delay"]], dtype=torch.float32))
    yield "vox.mel", obj["assets"]["mel_filters"].T
    yield "vox.window", torch.hann_window(cfg["n_fft"])

    trained = {k: v for k, v in obj["state_dict"].items() if k.startswith(("base.", "enc_", "dec_", "post_"))}
    for side in ("enc", "dec"):
        for name in (side + "_logits", "post_" + side + ".weight", "post_" + side + ".bias"):
            yield "vox." + name, trained.pop(name)
    with safe_open(folder / "model.safetensors", framework="pt") as f:
        remaining = set(f.keys())

        def take(name):
            remaining.remove(name)
            return f.get_tensor(name)

        # Only two tokens are ever looked up, and the teacher reads the decoder residuals before the final norm.
        tokens = take("language_model.model.embed_tokens.weight")
        yield "vox.bos", tokens[cfg["bos_id"]]
        yield "vox.pad", tokens[cfg["pad_id"]]
        remaining.remove("language_model.model.norm.weight")
        for i in (1, 2):
            name = f"audio_tower.embedder.conv{i}."
            weight = take(name + "weight")
            yield f"vox.conv{i}.weight", weight.transpose(1, 2).flatten(1)
            yield f"vox.conv{i}.bias", take(name + "bias")
            yield f"vox.proj{i}", take(f"multi_modal_projector.linear_{i}.weight")
        yield "vox.norm", take("audio_tower.norm.weight")
        for side, spec, path in (("enc", enc, "audio_tower"), ("dec", dec, "language_model.model")):
            for i in range(spec["num_hidden_layers"]):
                src = f"{path}.layers.{i}."
                dst = f"vox.{side}.{i}."
                if side == "enc":
                    yield dst + "attn_norm", take(src + "self_attn_layer_norm.weight")
                    yield dst + "ffn_norm", take(src + "final_layer_norm.weight")
                    yield dst + "down.bias", take(src + "mlp.down_proj.bias")
                else:
                    yield dst + "attn_norm", take(src + "input_layernorm.weight")
                    yield dst + "ffn_norm", take(src + "post_attention_layernorm.weight")
                    for j in (1, 2):
                        yield dst + f"ada{j}", take(src + f"ada_rms_norm.linear{j}.weight")
                for name in ("up", "gate", "down"):
                    yield dst + name + ".weight", take(src + f"mlp.{name}_proj.weight")
                for name in ("q", "k", "v", "o"):
                    proj = f"self_attn.{name}_proj."
                    yield dst + name + ".weight", take(src + proj + "weight")
                    if side == "enc":
                        if name != "k":
                            yield dst + name + ".bias", take(src + proj + "bias")
                    else:
                        # gguf-py counts a bare .lora_a/.lora_b pair as the matrix it would replace.
                        # Here the file also holds the base matrix, so each factor counts on its own.
                        for part in ("lora_a", "lora_b"):
                            yield dst + name + "." + part + ".weight", trained.pop(f"base.model.language_model.layers.{i}." + proj + part)
        if remaining or trained:
            raise ValueError(f"unrecognized Voxtral weights: {sorted(remaining | set(trained))}")
