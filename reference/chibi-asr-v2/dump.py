"""Runs chibi-asr-v2's official package on the CPU in float32 and saves the tensors the C++ port is checked against.

usage: uv run python dump.py <checkpoint folder> <out dir> <audio.wav>...

Each WAVE file, mono at 16 kHz, goes to <out dir>/chibi-asr-v2/<file name without .wav>/, the model's general.name. The
stages are the package's own methods, and the tokens those of recognize() and of a stream; the dump asserts that the
stages lead to the same tokens:

  audio             the samples as read, [N]
  features          the log-mel of the samples and the zeros recognize() adds after them, without the frames of
                    decoding.padding that the encoder with full context reads next, [T, 80]
  full_embed        with full context, the frames of the padding left out: the convolutions' output, [T50, 192]
  full_stack<s>     the output of stack s, at 50 Hz, [T50, width of s]
  full_encoded      the encoder's output, at 25 Hz, [T25, 256]
  stream_features   the log-mel a stream reads: the samples', then silence's to the end of the last chunk, [T, 80]
  stream_embed      of each chunk of the streaming encoder: the convolutions' output, [chunks, 16, 192]
  stream_stack<s>   the output of stack s, [chunks, 16, width of s]
  stream_encoded    the encoder's output, [chunks, 8, 256]
  decoder_contexts  the last two tokens of each hypothesis of the greedy decoding with full context, [n, 2]
  decoder_output    the predictor's output for each, projected for the joiner, [n, 256]
  joint_steps       the index in decoder_contexts of the output each frame of full_encoded was joined with, [T25]
  joint_output      the joiner's logits of each frame, before the penalty of the blank, [T25, vocabulary]

search/<mode>-beam<width>/ holds each search with config.json's penalties, `mode` "full" or "stream" and `width` 1
(greedy), 4 or 8, and search/<mode>-beam<width>-words/ the same with WORDS registered: ids.npy, the tokens; text.txt
and clean.txt, the text with fillers and without them; for a stream, partial_ids.npy and partial_ends.npy, the tokens
after each chunk one after another and where each ends; and with words, words.txt, a word a line, and score.npy, the
bonus of each of their tokens: the width's own, or for greedy search, whose width has none, GREEDY_SCORE. Where the best
two hypotheses at the end lie within NEAR_TIE of each other, a device that rounds to half precision may end with the
second: text_tie.txt and clean_tie.txt hold its texts, and the clip's folder has text_tie.txt too if the search is that
of text.txt.

<out dir>/chibi-asr-v2/spelled/ holds what the package makes of texts with fillers spelled in characters, which no clip
needs to speak: ids.npy and ends.npy, the tokens of every beginning of each text of SPELLED one after another and where
each ends, and clean.txt, a line for each, its text without fillers.

In a clip's folder, text.txt holds the text the package gives a request that sets nothing, greedy/text.txt that of greedy
search, where speech-api-check looks for a decoding other than the default, and meta.json the lengths and the texts.
"""

import argparse
import json
import os
import re
import shutil

import numpy as np
import soundfile
import torch
from chibi_asr_v2 import infer
from chibi_asr_v2.search import Beam, history

import pins

# Names the clips speak, one of them a word the model writes otherwise, and words no clip speaks.
WORDS = ["逆瀬川", "シミュラクラ", "龍", "カブトムシ", "AI"]
GREEDY_SCORE = 1.5
# The score per token within which two hypotheses may change places on a device: with the encoder's output that speech.cpp
# computed of the eight clips of clips.py in F32 on Metal, a hypothesis's moved against the best's by up to 0.00022, and in
# F16 on the CPU by up to 0.00049 (Apple M5, 2026-12-31). The best two of a search with full context lie 0.0023 apart or
# more on these clips but for those of numbers.wav with a beam of 8, 0.000009, which part over one 、.
NEAR_TIE = 0.0005
# Texts whose fillers are spelled in characters, but for those in brackets, which are the fillers' tokens: at the start,
# after each mark, after a token, several in a row, begun and not finished, as a part of other words, and with a token
# between their characters.
SPELLED = [
    "えー、今日は、あの、晴れです。あのー、明日は？えっと、雨！えーと、たぶん、ええと、雪です。",
    "あの、あのー、えっと、えーと、ええと、えー、はい、えー、えー、そうです。",
    "えーっと、あのね、えーとですね、あのーー、ええ、えっ、えーと",
    "その本は、あの店で見たあの、棚のえー、本です。ええ、そうです。あの",
    "[えー、]あの、今日は[えー、]えー、晴れ。[あの、]えっ[えー、]と、はい、え[あの、][ええと、]ーと、いいえ、[えっと、]あ[えー、]",
    "資料は[えー、]あのー、えっと、まだ[あの、]えっ、本当に[えー、][あの、]ええ、資料はえっと、明日[えっと、]えーと、[えー、]あの、出します。",
]

parser = argparse.ArgumentParser()
parser.add_argument("checkpoint")
parser.add_argument("out_dir")
parser.add_argument("audio", nargs="+")
args = parser.parse_args()

rec = infer.load(pins.checked(args.checkpoint))
config, model = rec.config, rec.model
rate = config.audio.sample_rate


def save(folder, name, value):
    array = np.asarray(value)
    kind = np.int32 if array.dtype.kind in "iu" else np.float32
    np.save(os.path.join(folder, name + ".npy"), np.ascontiguousarray(array).astype(kind))


def write_text(folder, name, text):
    with open(os.path.join(folder, name + ".txt"), "w", encoding="utf-8", newline="") as f:
        f.write(text)


def greedy_steps(encoded):
    """The predictor's and the joiner's outputs along the greedy decoding with full context, and its tokens."""
    penalty = next(s for s in config.decoding.searches if s.beam == 1).blank_penalty.full
    context = model.decoder.context
    contexts, outputs, steps, logits, tokens = [], [], [], [], []

    def predict():
        contexts.append(history(tokens, context))
        outputs.append(model.joiner.decoder_proj(rec.predict([contexts[-1]]))[0])

    predict()
    for frame in encoded:
        out = rec.join(frame[None], rec.predict([contexts[-1]]))[0]
        steps.append(len(outputs) - 1)
        logits.append(out)
        penalized = out.clone()
        penalized[0] -= penalty
        token = int(penalized.argmax())
        if token != 0:
            tokens.append(token)
            predict()
    return contexts, torch.stack(outputs), steps, torch.stack(logits), tokens


def runner_up(search):
    """The second hypothesis of a beam search by its score over its length, as Beam.tokens takes the first, if it lies
    within NEAR_TIE of it."""
    if not isinstance(search, Beam) or len(search.hypotheses) < 2:
        return None
    context, words = model.decoder.context, search.dictionary
    ranked = sorted(((h.score + (words.final(h.word) if words else 0.0)) / (len(h.tokens) + context), h.tokens) for h in search.hypotheses)
    assert ranked[-1][1] == search.tokens
    return ranked[-2][1] if ranked[-1][0] - ranked[-2][0] < NEAR_TIE else None


def search(folder, mode, beam, words, samples, encoded):
    """One search of `samples` by the package's entry point, checked against the stages' `encoded` frames."""
    options = {"beam": beam}
    if words:
        options["words"] = words
        chosen = next(s for s in config.decoding.searches if s.beam == beam).word_score
        options["word_score"] = GREEDY_SCORE if chosen is None else chosen
    out = os.path.join(folder, "search", f"{mode}-beam{beam}" + ("-words" if words else ""))
    # A dump of before may hold a text_tie.txt that this one does not write.
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out)
    if mode == "full":
        found = rec.recognize(samples, **options)
        tokens, text = found.tokens, found.text
        staged = rec.search("full", **options)
        staged.advance(encoded)
        assert staged.tokens == tokens
    else:
        stream = rec.stream(**options)
        # The stages' chunks are the stream's own; the package's stream is run to say so.
        stream.accept(samples)
        text, tokens = stream.finish(), stream.tokens
        staged, partial, ends = rec.search("stream", **options), [], []
        for chunk in encoded:
            staged.advance(chunk)
            partial += staged.tokens
            ends.append(len(partial))
        assert staged.tokens == tokens
        save(out, "partial_ids", np.array(partial, dtype=np.int32))
        save(out, "partial_ends", np.array(ends, dtype=np.int32))
    save(out, "ids", np.array(tokens, dtype=np.int32))
    write_text(out, "text", text)
    write_text(out, "clean", rec.text(tokens, fillers=False))
    second = runner_up(staged)
    if second:
        write_text(out, "text_tie", rec.text(second))
        write_text(out, "clean_tie", rec.text(second, fillers=False))
    if words:
        write_text(out, "words", "\n".join(words))
        save(out, "score", np.array([options["word_score"]], dtype=np.float32))
    return text


def spelled(folder):
    """What the package makes of every beginning of each text of SPELLED."""
    os.makedirs(folder, exist_ok=True)
    beginnings = []
    for text in SPELLED:
        parts = re.split(r"\[(.*?)\]", text)
        shown = [t for i, part in enumerate(parts) for t in ([part] if i % 2 else part)]
        ids = [config.tokens.index(t) for t in shown]
        beginnings += [ids[:n] for n in range(1, len(ids) + 1)]
    save(folder, "ids", np.concatenate(beginnings))
    save(folder, "ends", np.cumsum([len(b) for b in beginnings]))
    write_text(folder, "clean", "".join(rec.text(b, fillers=False) + "\n" for b in beginnings))


spelled(os.path.join(args.out_dir, config.name, "spelled"))
for path in args.audio:
    samples, read_rate = soundfile.read(path, dtype="float32")
    assert read_rate == rate and samples.ndim == 1, f"{path} is not mono at {rate} Hz"
    name = os.path.splitext(os.path.basename(path))[0]
    out = os.path.join(args.out_dir, config.name, name)
    os.makedirs(out, exist_ok=True)

    tail = np.zeros(config.decoding.tail * config.audio.hop, np.float32)
    features = rec.log_mel(np.concatenate([samples, tail]))
    full = rec.encode(features)
    save(out, "audio", samples)
    save(out, "features", features)
    save(out, "full_embed", full.embed)
    for s, stack in enumerate(full.stacks):
        save(out, f"full_stack{s}", stack)
    save(out, "full_encoded", full.out)

    heard = rec.log_mel(samples)
    chunks = rec.chunks(heard)
    read = len(chunks) * 2 * config.stream.chunk + model.encoder_embed.ahead
    save(out, "stream_features", torch.cat([heard, rec.silence.expand(read - len(heard), -1)]))
    save(out, "stream_embed", torch.stack([c.embed for c in chunks]))
    for s in range(len(chunks[0].stacks)):
        save(out, f"stream_stack{s}", torch.stack([c.stacks[s] for c in chunks]))
    save(out, "stream_encoded", torch.stack([c.out for c in chunks]))

    contexts, outputs, steps, logits, tokens = greedy_steps(full.out)
    assert tokens == rec.recognize(samples, beam=1).tokens
    save(out, "decoder_contexts", np.array(contexts, dtype=np.int32))
    save(out, "decoder_output", outputs)
    save(out, "joint_steps", np.array(steps, dtype=np.int32))
    save(out, "joint_output", logits)

    texts = {}
    for mode, encoded in (("full", full.out), ("stream", [c.out for c in chunks])):
        for beam in [s.beam for s in config.decoding.searches]:
            for words in ([], WORDS):
                texts[f"{mode}-beam{beam}" + ("-words" if words else "")] = search(out, mode, beam, words, samples, encoded)
    text = rec.recognize(samples).text
    default = f"full-beam{config.decoding.beam}"
    assert text == texts[default]
    for name in ("text.txt", "text_tie.txt"):
        found = os.path.join(out, "search", default, name)
        if os.path.exists(found):
            shutil.copyfile(found, os.path.join(out, name))
        elif os.path.exists(os.path.join(out, name)):
            os.remove(os.path.join(out, name))
    os.makedirs(os.path.join(out, "greedy"), exist_ok=True)
    write_text(os.path.join(out, "greedy"), "text", texts["full-beam1"])
    meta = {"repository": pins.REPOSITORY, "revision": pins.REVISION, "torch": torch.__version__, "audio": os.path.basename(path),
            "seconds": len(samples) / rate, "feature_frames": len(features), "encoded_frames": len(full.out), "chunks": len(chunks),
            "text": text, "searches": texts, "words": WORDS, "greedy_score": GREEDY_SCORE}
    with open(os.path.join(out, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: meta[k] for k in ("audio", "seconds", "encoded_frames", "chunks", "text")}, ensure_ascii=False), flush=True)
