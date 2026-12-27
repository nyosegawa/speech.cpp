"""Dump the official SuperBPE vocabulary, text and prompt cases.
Usage: uv run text.py CHECKOUT ARTIFACT OUTPUT
"""

import argparse
import json
from pathlib import Path
import random
import unicodedata

import torch
from gguf import GGUFWriter, GGUFValueType as Type

from pins import verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    verify(args.checkout, args.artifact)
    from zonos3 import config, prompt, tokenizer
    from zonos3.program import TEXT_PAD

    folder = args.output
    folder.mkdir(parents=True, exist_ok=True)
    source = args.artifact / "tokenizer.json"
    tok = tokenizer.SuperBPE.load(source)
    from stream import dump
    m = config.ModelConfig.from_params(json.loads((args.artifact / "config.json").read_text())["model"])
    dump(folder, tok, m.x_user)
    w = GGUFWriter(folder / "text.gguf", "zonos3-small-text")
    w.add_uint32("speech.layout", 1)

    def array(key, values, kind):
        w.add_key_value("text." + key, list(values), Type.ARRAY, sub_type=kind)

    array("tokens", sorted(tok.vocab, key=tok.vocab.get), Type.STRING)
    array("merges", (" ".join(pair) for pair in tok.ranks), Type.STRING)
    array("new_letters", (x for pair in tokenizer._U16_L for x in pair), Type.INT32)
    array("new_numbers", (x for pair in tokenizer._U16_N for x in pair), Type.INT32)
    array("zeros", (x for x in range(0x110000) if unicodedata.decimal(chr(x), -1) == 0), Type.INT32)
    array("pause_edges", config.PAUSE_EDGES, Type.FLOAT64)
    array("pause_tags", (config.pause_surface(i + 1) for i in range(len(config.PAUSE_EDGES))), Type.STRING)
    w.add_uint32("text.offset", config.BPE_OFFSET)
    for name in ["system", "end", "more", "eot", "tts", "asr", "assistant", "audio", "user", "stream", "pauses", "pause:1", "speaker:1", "backchannel:1"]:
        w.add_uint32("text." + name.split(":")[0], config.TOKENS[name])
    w.add_uint32("text.pad", TEXT_PAD)
    w.add_uint32("ref.tts", m.refcomp_x_tts)
    w.add_uint32("ref.asr", m.x_user)
    w.add_uint32("text.limit", prompt.INSTRUCTION_TOKENS)
    w.add_string("text.labels", prompt.SPEAKER_LABEL_INSTRUCTION)
    w.add_string("text.earlier", prompt.EARLIER_INSTRUCTION)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()

    def decoded(ids):
        decoder = tokenizer.StreamDecoder(tok)
        return "".join(decoder.push(i) for i in ids) + decoder.flush()

    cases = ["", "こんにちは、世界。", "Hello   world! 1234567", "a\u0301 café\t!?//\n",
             "<|pad|>a<|endoftext|>", "東京で[笑い声] １２３４５!!", "[speaker:0] [speaker 1] [speaker:16] [speaker:17]",
             "[backchannel:speaker:2] hi [pause:0.34] [pause:0.35s]", "[speaker:２][pause:０.５]",
             " \u3000 ‼️👍🏽️  \n\r\n//  ", "はい。[pause:1.4999999999]いいえ。"]
    cases += ["a" * 511, "明日の東京は晴れで、最高気温は二十四度の予報です。" * 80,
              "the rain in Spain falls mainly on the plain " * 40]
    cases += [f"[pause:{edge}s]" for edge in config.PAUSE_EDGES]
    rng = random.Random(1)
    alphabet = " abCdef'1234567890!?\t\n\r/ あいうＡＢ！１２ 。😀и\u0308\u1c89\U00010d40"
    cases += ["".join(rng.choices(alphabet, k=rng.randrange(1, 100))) for _ in range(300)]
    with (folder / "text.tsv").open("w", encoding="utf-8") as f:
        for text in cases:
            ids = tok.chat_text_ids(text)
            print(text.encode().hex(), ",".join(map(str, ids)), decoded(ids).encode().hex(), sep="\t", file=f)

    with (folder / "prompt.tsv").open("w", encoding="utf-8") as f:
        def case(task, text="", instruction="", context="", frames=0, speakers=False, pauses=False):
            codes = torch.zeros(frames, 1024)
            if task == "tts":
                voices = [prompt.Reference(codes, context)] if frames else []
                if speakers:
                    voices.append(prompt.Reference(torch.zeros(frames + 3, 1024), "Second voice."))
                req = prompt.tts(tok, text, voices, instruction or None, pauses, x_tts=m.refcomp_x_tts)
            else:
                instr = prompt.asr_instructions(tok, [instruction] if instruction else [], speakers, context, pauses)
                req = (prompt.asr_stream(tok, instr, x_user=m.x_user) if task == "stream" else
                       prompt.asr(tok, codes, instr, pauses, x_user=m.x_user))
            rows = prompt.build_rows(req.ops)
            ids = rows.tokens[:, -1].tolist()
            if task == "tts" and hasattr(req.program, "turns"):
                from zonos3.program import END, USER, TOKENS, ASSISTANT, AUDIO
                for k, words in req.program.turns[1:]:
                    ids.extend([END, USER, TOKENS[f"speaker:{k}"], *tok.chat_text_ids(words), ASSISTANT, AUDIO])
            print(task, text.encode().hex(), instruction.encode().hex(), context.encode().hex(), frames, int(speakers),
                  int(pauses), ",".join(map(str, ids)), sep="\t", file=f)
        case("tts", "こんにちは。")
        case("tts", "音声です。[pause:0.5]続きです。", "落ち着いた声", "サンプルです。", 19)
        case("tts", "[speaker:1] Hi. [speaker:2] Good morning.")
        case("tts", "[speaker:2] Hello. [speaker:1] Hi.", context="First voice.", frames=22, speakers=True)
        case("tts", "[speaker:2] はい。 [pause:0.5] [speaker:1] いいえ。", frames=23, speakers=True)
        case("asr", frames=19)
        case("asr", frames=74, speakers=True)
        case("asr", frames=48, instruction="Describe the delivery and background in brackets.", context="冒頭の 発話です。")
        case("asr", frames=3, pauses=True, context="日本語の長い文章です。" * 80)
        case("stream", instruction="Transcribe every word.")


if __name__ == "__main__":
    main()
