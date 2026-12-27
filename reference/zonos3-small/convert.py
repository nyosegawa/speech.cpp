"""Convert the pinned Q4 backbone and the float32 acoustic and vocabulary dumps to a task GGUF.
Usage: uv run convert.py ARTIFACT GGUF_DIR INPUT_DUMP TEXT_DUMP OUTPUT [--codec CODEC_DUMP]
Use the checkout and native zonos3/ artifact pinned in pins.py. GGUF_DIR is the gguf/ folder of the same revision.
Generate the stage inputs from this directory with:
  uv run --frozen dump.py CHECKOUT ARTIFACT out/input
  uv run --frozen text.py CHECKOUT ARTIFACT out/text
  uv run --frozen codec.py CHECKOUT ARTIFACT out/codec
  uv run --frozen convert.py ARTIFACT GGUF_DIR out/input out/text ZONOS3-Small-ASR-Q4_0.gguf
  uv run --frozen convert.py ARTIFACT GGUF_DIR out/input out/text ZONOS3-Small-TTS-Q4_0.gguf --codec out/codec
The file recognizes speech unless --codec supplies the ZAC decoder for synthesis.
"""

import argparse
import hashlib
import json
from pathlib import Path

from gguf import GGUFReader, GGUFWriter

from pins import FILES, REVISION


def backbone(reader):
    names = {
        "audio_embd.0.weight": "emb.audio0", "audio_embd.1.weight": "emb.audio1", "text_embd.weight": "emb.text",
        "attnres_q.weight": "queries", "output_norm.weight": "out_norm", "output.weight": "head.audio",
        "output_text.weight": "head.text",
    }
    layers = {
        "attn_norm.weight": "attn_norm", "ffn_norm.weight": "ffn_norm", "gdn_conv.weight": "ssm_conv1d",
        "gdn_A_log": "ssm_a_log", "gdn_dt_bias": "ssm_dt_bias", "gdn_norm.weight": "ssm_norm",
        "attn_in.weight": "attn_in", "attn_temp": "temp_abs", "ffn_up.weight": "up", "ffn_gate.weight": "gate",
        "ffn_down.weight": "down", "ffn_latent_down.weight": "compress", "ffn_latent_up.weight": "expand",
        "router.weight": "router", "router_bias": "bias", "ffn_up_exps.weight": "up", "ffn_gate_exps.weight": "gate",
        "ffn_down_exps.weight": "down",
    }
    for tensor in reader.tensors:
        key, a, kind = tensor.name, tensor.data, tensor.tensor_type
        if key in names:
            yield names[key], a, kind
            continue
        block, number, suffix = key.split(".", 2)
        prefix = f"{block}.{number}."
        if suffix == "gdn_in.weight":
            if len(a) != 9264:
                raise ValueError(f"{key}: expected 9264 rows")
            for part, lo, hi in (("qkv", 0, 6144), ("z", 6144, 9216), ("a", 9216, 9240), ("b", 9240, 9264)):
                yield prefix + "ssm_in_" + part, a[lo:hi], kind
        elif suffix == "attn_output.weight":
            yield prefix + ("wo" if int(number) % 4 == 3 else "ssm_out"), a, kind
        else:
            yield prefix + layers[suffix], a, kind


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("artifact", "gguf", "input", "text", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--codec", type=Path)
    args = parser.parse_args()
    weights = args.gguf / "backbone-q4_0.gguf"
    config = args.artifact / "config.json"
    for path, sha in [(weights, "c6704fd635212e40fea80ea8c99a054922999a807e61e22a4cf2094e3940114f"),
                      (config, FILES["config.json"][1])]:
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != sha:
                raise ValueError(f"{path}: expected the file at {REVISION}")
    cfg = json.loads(config.read_text())["model"]
    speech, text = GGUFReader(args.input / "input.gguf"), GGUFReader(args.text / "text.gguf")
    tensors = list(backbone(GGUFReader(weights)))
    tensors.extend((t.name, t.data, t.tensor_type) for t in speech.tensors)
    if args.output.exists():
        raise FileExistsError(args.output)
    sources = [(speech, ("wave.", "ref.")), (text, ("text.",))]
    if args.codec:
        codec = GGUFReader(args.codec / "codec.gguf")
        tensors.extend((t.name, t.data, t.tensor_type) for t in codec.tensors)
        sources.append((codec, ("zac.",)))
    task = "synthesis" if args.codec else "recognition"
    label = "TTS" if args.codec else "ASR"
    writer = GGUFWriter(args.output, "zonos3-small-" + label.lower())
    repo = "https://huggingface.co/Zyphra/ZONOS3-Small"
    for key, value in {"name": f"ZONOS3-Small · {label}", "organization": "Zyphra", "basename": "ZONOS3-Small",
                       "size_label": "61B", "finetune": label, "license": "Apache-2.0",
                       "source.repo_url": repo, "source.url": f"{repo}/tree/{REVISION}"}.items():
        writer.add_string("general." + key, value)
    writer.add_array("general.languages", sorted("af am ar as ast az ba be bg bn bo br bs ca ceb ckb cs cy da de el en eo es et eu fa ff fi fil fr ga gl gu ha he hi hr ht hu hy id ig is it ja jv ka kab kam kea kk km kn ko ku ky la lb lg ln lo lt luo lv mg mhr mi mk ml mn mr ms mt my nb ne nl nn no nso ny oc om or pa pl ps pt ro ru rw sa sd si sk sl sn so sq sr su sv sw ta te tg th tk tl tn tr ts tt ug uk umb ur uz vi wo wuu xh yi yo yue zh zu".split()))
    writer.add_uint32("general.file_type", 2)
    writer.add_uint32("general.quantization_version", 2)
    writer.add_string("speech.task", task)
    writer.add_string("speech.requires", "0.20.2")
    writer.add_string("speech.language_use", "checked")
    writer.add_uint32("speech.sample_rate", 44100)
    if args.codec:
        writer.add_string("wave.sha256", FILES["wave_encoder.safetensors"][1])
        writer.add_float32("lm.temperature", 0.75)
        writer.add_uint32("lm.top_k", 80)
        writer.add_float32("lm.top_p", 0.69)
        writer.add_float32("lm.penalty", 2.4)
        writer.add_uint32("zac.max_frames", 256)
    writer.add_uint32("speech.layout", 1)
    for key, source in (("lm.period", "rope_theta"), ("lm.eps", "norm_eps"), ("lm.softcap", "loss_softcap")):
        writer.add_float32(key, cfg[source])
    for reader, prefixes in sources:
        for key, field in reader.fields.items():
            if key.startswith(prefixes):
                writer.add_key_value(key, field.contents(), field.types[0],
                                     sub_type=field.types[-1] if len(field.types) > 1 else None)
    for name, array, kind in tensors:
        writer.add_tensor_info(name, array.shape, array.dtype, array.nbytes, raw_dtype=kind)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    for name, array, _ in tensors:
        writer.write_tensor_data(array)
    writer.close()


if __name__ == "__main__":
    main()
