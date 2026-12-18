"""Runs a pinned NeMo FastConformer on the CPU in float32 and saves the tensors the C++ port is checked against.

usage: uv run python dump.py [--mode <mode>] [--speaker <voiceprint.npy>] <model> <out dir> <audio.wav>...
       uv run python dump.py --times <model> <out dir>
       uv run python dump.py --greedy <model> <out dir>
       uv run python dump.py --texts <model> <out dir>
       uv run python dump.py --words <words.json> <model> <out dir>
       uv run python dump.py --stream <chunk>,<right> [--mode <mode>] [--speaker <voiceprint.npy>] <model> <out dir>
           [<dump folder>...]
       uv run python dump.py --stream <chunk>,<right> --words <words.json> <model> <out dir> [<dump folder>...]

Each WAVE file, mono at the model's sample rate, goes to <out dir>/<model>/<file name without .wav>/, or for a transcript
mode other than the model's default, which --mode names for a model that has modes (Haas-ja-v1.5), to
<out dir>/<model>/<mode>/<file name without .wav>/, decoded and timed in that mode. With --speaker, for a model with a
speaker condition (Haas-ja-v1.5), the model follows the speaker of a voiceprint that dump_speaker.py saved, in focus
mode, and the dumps go to <out dir>/<model>/[<mode>/]focus/<the voiceprint's case>/<file name without .wav>/ with the
voiceprint beside them as voiceprint.npy, [dim], and its case in meta.json. The model hears
it with the silence its pin's edge_silence_seconds gives on either side, as the checkpoint's own package pads it, and
NeMo's transcribe() reads that from a WAVE file of float32 samples. The
stages are those of the official forward pass and of the default decoding of its transducer (greedy TDT, or beam
search over RNN-T) or its CTC head (greedy), in evaluation (no dither), recorded with hooks:

  audio          the samples as read, [N]
  features       the normalized log-mel features of the valid frames, [frames, mels]
  subsampled     the subsampling's output, before the encoder scales it by sqrt(d_model), [T, d_model]
  layers         the output of each conformer layer, [layers, T, d_model]
  encoded        the encoder's output, [T, d_model]

then for a transducer

  pred_labels    the label of each step of the prediction network in decoding order, the blank first, [n]
  pred_parents   the step whose state each step continues, -1 for the zero state at the start; in greedy decoding
                 each step continues the one before it, in beam search the step of its hypothesis' labels, [n]
  pred_output    the prediction network's output for each, [n, hidden]
  joint_frames   the encoder frame of each evaluation of the joint, [k]
  joint_steps    the index in pred_labels of the prediction network's output each evaluation used, [k]
  joint_output   the joint's output for each, a log-softmax over the tokens, the blank and a TDT joint's durations
                 together as the joint returns it on the CPU, [k, vocabulary + 1 + durations]
  ids            the token ids of the decoding, [m]

or for a CTC head

  log_probs      the head's output, a log-softmax over the tokens and the blank, [T, vocabulary + 1]
  frame_labels   the label greedy decoding takes on each frame, its argmax, [T]
  ids            the token ids of the decoding, each run of a token in frame_labels once, without the blank, [m]

text.txt holds the text in UTF-8 without a newline, and meta.json the same text, the lengths and the transcript mode,
or null for a model without modes. The text of the
stages is asserted to equal what the official transcribe() returns with the model's default decoding.

Then each file goes through transcribe(timestamps=True), whose ids and text are asserted to be the stages', and the
times it gives are saved beside them, the offsets in encoder frames and the times in seconds as NeMo computes them:

  token_timestep   the time index the decoding recorded with each token, [m]: the frame it was emitted on in greedy
                   TDT decoding, the step of the search (the frame plus the tokens before it) in the beam search,
                   the frame its run starts on in transcribe()'s frame labels for CTC
  token_duration   the duration greedy TDT decoding predicted with each token, in frames, [m]; TDT only
  token_offsets    the start and end offset of each token in frames, as compute_rnnt_timestamps() or
                   compute_ctc_timestamps() gives them, [m, 2]
  token_seconds    the same in seconds, float64, [m, 2]
  segment_offsets  the start and end offset of each segment in frames, [s, 2]
  segment_seconds  the same in seconds, float64, [s, 2]

segments.txt holds the text of each segment on a line of its own, and times.json all of it with the words, each
token's text and the settings the times depend on: the separators, whether the checkpoint sets them, the punctuation
marks, the subsampling factor and the window stride. With --times, the times alone are added to every dump of the
model under <out dir>/<model>/, from the audio.npy each holds.

--greedy, --texts and --words take a transducer.

With --greedy, for a model whose default decoding is RNN-T's beam search, every dump of the model under
<out dir>/<model>/ gains a folder greedy/ with NeMo's greedy decoding of the dump's encoder output, as
change_decoding_strategy() sets it up for the strategy greedy_batch with the rest of the checkpoint's decoding
settings, its greedy max_symbols among them: GreedyBatchedRNNTInfer's label looping. It holds ids.npy and text.txt,
meta.json with the text, the most tokens on one frame and the evaluations of the joint and steps of the prediction
network the decoding took, and the times of transcribe(timestamps=True) with the same decoding, as above, whose
token_timestep is the frame each token was emitted on. The ids and their frames are asserted to be those of the
strategy greedy as well (GreedyRNNTInfer, which goes frame by frame), and the text that of transcribe() of the dump's
audio. The folder holds no features.npy, so that the checks do not take it for a dump of the default decoding.

With --texts, for a model whose vocabulary has byte pieces, <out dir>/<model>/texts/ holds the text NeMo's decoding
writes (decode_tokens_to_str_with_strip_punctuation()) for token sequences that hold them: each character Python's \s
takes, written in byte pieces, before each of the vocabulary's punctuation marks and before a piece that is none, and
bytes that make no UTF-8 character, alone and between pieces. ids.npy holds the sequences one after the other and
id_offsets.npy where each begins, with their end last; text.npy the UTF-8 of the texts and text_offsets.npy the same.

With --words, for Haas, every dump of the model under <out dir>/<model>/ gains a folder words/<name>/ for each custom
vocabulary of the JSON file, a list of {"name", "words", "alpha", "guard"} whose words are entries of
Vocabulary.parse(), recognized from the dump's encoder output as Haas-ASR's boosting.transcribe() recognizes audio:

  spellings.txt    the spellings the words are boosted in, one a line (Vocabulary.spellings)
  word_tokens      the token sequences of every spelling, in order, one after the other, [w], with word_offsets [n + 1]
                   where each begins, their end last, and word_spellings [n], the spelling each is of
  tree_arcs        the compiled tree's arcs: from, to, token, [a, 3], and tree_weights their bonuses, [a]
  tree_states      its states: arcs start, arcs end, order and the state each backs off to, [s, 4], and
                   tree_backoffs the bonus of backing off, [s]
  plain_ids        the token ids of the decoding without the words, [m], and boosted_ids those with them, [k]

and meta.json with the vocabulary, the texts of the two decodings, whether the audio has speech (has_speech()), the
guarded text where the guard runs, and the text Haas-ASR gives, which is asserted to be the text of
haas_asr.transcribe() of the dump's audio.

With --stream, for a model trained to stream as well (Haas-ja-v1.5's `unified` config), the audio of each dump folder
named under <out dir>/<model>/ (as 2630315561484880103 or focus/10s/mix-1036356791308610933-2630315561484880103), or of
every dump directly under it where none is named, is streamed as haas_asr.transcribe_streaming() streams it, with a chunk
and a right context in encoder frames of 80 ms, in the mode --mode names or the model's default, following --speaker's
voiceprint where it is given, into <out dir>/<model>/stream-<chunk x 80>ms-<right x 80>ms/[<mode>/][focus/<the
voiceprint's case>/]<the folder's name>/, the mode's folder for a mode other than the default. Haas-ASR's buffered steps (streaming._encoder_chunks()) run on the audio with a chunk of silence after it, each
on a buffer of the left context, the chunk and the right context, of which the preprocessor hears the samples before the
audio's end, and the greedy TDT decoding continues from step to step on the chunk's frames:

  audio            the samples as read, [N]
  steps            for each step, the buffer's first sample, its samples, those of them that are audio, the encoder
                   frames of its left context (the window's offset) and the frames after them it decodes, [S, 5]
  ids              the token ids of the decoding, [m]
  token_frames     the frame each was emitted on, counted over the frames the steps decode one after another, [m]

and, for the step after which the whole left context is in the buffer (or the middle step where none is) and the last:

  buffer_steps     the two steps' indices, [2]
  buffer_frames    the preprocessor's valid frames of each buffer, [2]
  buffer_mels      those frames, normalized over the buffer, one buffer after the other, [sum of buffer_frames, mels]
  buffer_encoded   the encoder's output on each buffer's valid frames with the streaming window, [sum of T, d_model]
  voiceprint       --speaker's voiceprint, where it is given, [dim]

text.txt holds the text, asserted to be transcribe_streaming()'s, and meta.json it with the window, the options a
request gives for it (chunk_size_ms and right_context_ms), the mode and the voiceprint's case. The folder holds no features.npy, so that the
checks of the offline stages do not take it for a dump of theirs.

With --stream and --words, the audio of each such stream dump, which --stream wrote before, is streamed again with each
custom vocabulary of the JSON file (as --words takes it) by a haas_asr.StreamSession, pushed a chunk at a time and
stepped whenever a step is ready, then flushed: each step decodes its frames without and with the words from one
encoder pass, and boosting.StreamGuard settles the text. Its folder gains words/<name>/meta.json with the vocabulary
and, for each step in order, the texts of the two decodings so far, whether the audio heard so far has speech, whether
the step is the last (StreamGuard.finish()) and the settled text after it; and the session's text, asserted to be
transcribe_streaming()'s with the vocabulary, whose steps are asserted to be the session's. words/encoded.npy holds the
encoder's output of the frames each step decodes, one step after the other, [sum of the decoded frames of steps.npy,
d_model], which every vocabulary decodes. The encoder's output of a buffer is computed once and reused for every
vocabulary and both calls, which hear the same buffers. The session's two decodings, two rows of a batch in each step,
are recorded as the stages' are, and the evaluations of the joint each one took are followed from frame 0 by the
argmaxes of the joint's outputs, asserted to emit the session's tokens on their frames:

  words/<name>/plain.npy     those of the decoding without the words, [k, 4]: the frame, counted as in encoded.npy,
                             the index of the prediction network's output, that of the joint's output, and the label
                             the decoding took, the blank or the token it emitted
  words/<name>/boosted.npy   those of the decoding with the words, [k, 4]
  words/joint/pred_output    the prediction network's outputs they index, [n, hidden]
  words/joint/joint_output   the joint's outputs they index, a log-softmax over the tokens, the blank and the
                             durations together as the joint returns it on the CPU, [u, vocabulary + 1 + durations]

Each output is kept once for every decoding of the dump. The decoding without the words is not the same to the bit
with every vocabulary: the prediction network computes the two rows of a batch together, and its outputs round
otherwise beside another second row.
"""

import argparse
import contextlib
import copy
import json
import os
import tempfile

import numpy as np
import soundfile
import torch
from nemo.collections.asr.models import EncDecCTCModel
from omegaconf import open_dict
from sentencepiece import sentencepiece_model_pb2

from pins import MODELS, NEMO, restore

parser = argparse.ArgumentParser()
parser.add_argument("--times", action="store_true", help="add the times to the model's existing dumps")
parser.add_argument("--greedy", action="store_true", help="add NeMo's greedy decoding to the model's existing dumps")
parser.add_argument("--texts", action="store_true", help="write NeMo's texts of token sequences with byte pieces")
parser.add_argument("--words", help="add Haas-ASR's recognition with each custom vocabulary of this JSON file to the dumps")
parser.add_argument("--mode", help="the transcript mode to decode the WAVE files or the stream in, of a model that has modes")
parser.add_argument("--speaker", help="a voiceprint.npy of dump_speaker.py, whose speaker the model follows in focus mode")
parser.add_argument("--stream", help="stream the dumps' audio with this chunk and right context in encoder frames, as 2,8")
parser.add_argument("model", choices=sorted(MODELS))
parser.add_argument("out_dir")
parser.add_argument("audio", nargs="*")
args = parser.parse_args()
if args.times + args.greedy + args.texts + bool(args.words) + bool(args.stream) > (2 if args.stream and args.words else 1):
    parser.error("give one of --times, --greedy, --texts, --words and --stream, or --stream with --words")
if not args.stream and (args.times or args.greedy or args.texts or bool(args.words)) == bool(args.audio):
    parser.error("give WAVE files, or --times, --greedy, --texts or --words without them")
if args.mode and not (args.audio or args.stream):
    parser.error("--mode takes WAVE files or --stream")
if args.speaker and not (args.audio or args.stream):
    parser.error("--speaker takes WAVE files or --stream")

pin = MODELS[args.model]
model = restore(pin)
modes = list(getattr(model, "modes", []))
if args.mode:
    if args.mode not in modes:
        parser.error(f"{args.model} has the transcript modes {modes}, not {args.mode!r}")
    # Haas-ASR's ModeTransducerModel decodes every later call in the mode set, transcribe() and the decoding alike.
    model.set_mode(args.mode)
mode = model.mode if modes else None
mode_dir = [mode] if modes and mode != modes[0] else []
# Haas-ASR's use_speaker() hooks the FiLM onto the encoder for every call in its block, the stages and transcribe() alike.
if args.speaker:
    if not getattr(model, "has_speaker_condition", False):
        parser.error(f"{args.model} has no speaker condition; --speaker takes a model with one")
    voiceprint = np.load(args.speaker).astype(np.float32)
    speaker_case = os.path.basename(os.path.dirname(os.path.abspath(args.speaker)))
    mode_dir += ["focus", speaker_case]


def focus():
    """The block in which the model follows --speaker's voiceprint, or does what it does without one."""
    return model.use_speaker(torch.from_numpy(voiceprint)) if args.speaker else contextlib.nullcontext()


ctc = isinstance(model, EncDecCTCModel)
if ctc and (args.greedy or args.texts or args.words):
    parser.error(f"{args.model} decodes with a CTC head; --greedy, --texts and --words take a transducer")
sample_rate = int(model.cfg.preprocessor.sample_rate)
edge = round(pin.get("edge_silence_seconds", 0) * sample_rate)
# The checkpoint's own decoding settings, which change_decoding_strategy() replaces with the ones it is given.
checkpoint_decoding = copy.deepcopy(model.cfg.decoding)
if args.greedy and type(model.decoding.decoding).__name__ != "BeamRNNTInfer":
    parser.error(f"{args.model} decodes greedily by default; its dumps hold that decoding already")
# A hybrid checkpoint has a CTC head beside its transducer; transcribe() decodes with the transducer while cur_decoder
# is "rnnt".
assert getattr(model, "cur_decoder", "rnnt") == "rnnt"
# transcribe(timestamps=True) merges every default of the decoding's configuration into the checkpoint's, so what the
# checkpoint itself sets is read before.
set_by_checkpoint = {key: key in model.cfg.decoding for key in ("segment_seperators", "word_seperator", "segment_gap_threshold")}

# The decoding calls the prediction network on the label each hypothesis ends with, from the state its labels before
# left, projects the outputs and the encoder's frames for the joint, and evaluates the joint on pairs of them: one at a
# time in greedy decoding, a batch of the beam's hypotheses at a time in beam search. These wrappers record every row.
# Rows are told apart by their bytes, which equal tensors share and which the decoding copies without change. They record
# the decoding of the stages alone, not that of transcribe(), whose encoder output need not be the stages' to the bit: with
# NeMo 2.7.3 it was not for Haas's 25.5 s input.
calls = {"recording": False}
if not ctc:
    predict, project_encoder, project_prednet, joint_after_projection = (
        model.decoder.predict, model.joint.project_encoder, model.joint.project_prednet, model.joint.joint_after_projection)


def row_key(x):
    return x.detach().contiguous().numpy().tobytes()


def recording_predict(y, state, *a, **k):
    out = predict(y, state, *a, **k)
    if not calls["recording"]:
        return out
    assert y.shape[1] == 1
    for r in range(y.shape[0]):
        # The state a row continues: none or zeros at the start of the sequence, else what an earlier row left.
        parent = -1
        if state is not None and any(bool(s[:, r].any()) for s in state):
            parent = calls["states"][row_key(torch.cat([s[:, r] for s in state]))]
        calls["states"].setdefault(row_key(torch.cat([s[:, r] for s in out[1]])), len(calls["pred"]))
        calls["pred"].append((int(y[r, 0]), parent, out[0][r, 0].clone()))
        calls["outputs"].setdefault(row_key(out[0][r, 0]), len(calls["pred"]) - 1)
    return out


def recording_project_encoder(f):
    out = project_encoder(f)
    if not calls["recording"]:
        return out
    for x, p in zip(f.reshape(-1, f.shape[-1]), out.reshape(-1, out.shape[-1])):
        calls["projected_frames"][row_key(p)] = calls["frames"][row_key(x)]
    return out


def recording_project_prednet(g):
    out = project_prednet(g)
    if not calls["recording"]:
        return out
    for x, p in zip(g.reshape(-1, g.shape[-1]), out.reshape(-1, out.shape[-1])):
        calls["projected_steps"][row_key(p)] = calls["outputs"][row_key(x)]
    return out


def recording_joint(f, g):
    out = joint_after_projection(f, g)
    if not calls["recording"]:
        return out
    f, g, o = f.reshape(-1, f.shape[-1]), g.reshape(-1, g.shape[-1]), out.reshape(-1, out.shape[-1])
    assert f.shape[0] == g.shape[0] == o.shape[0]
    for r in range(o.shape[0]):
        calls["joint"].append((calls["projected_frames"][row_key(f[r])], calls["projected_steps"][row_key(g[r])], o[r].clone()))
    return out


if not ctc:
    model.decoder.predict, model.joint.project_encoder, model.joint.project_prednet, model.joint.joint_after_projection = (
        recording_predict, recording_project_encoder, recording_project_prednet, recording_joint)


def collapsed(labels):
    """The tokens of a CTC decoding's frame labels and the frame each one's run starts on, as decode_hypothesis()
    folds them: each run of a token once, the blank none."""
    blank = model.decoding.blank_id
    ids, frames, previous = [], [], blank
    for t, label in enumerate(labels):
        if label != blank and label != previous:
            ids.append(label)
            frames.append(t)
        previous = label
    return ids, frames


def decode_ctc(saved, encoded, length):
    """Saves the CTC head's output and greedy decoding of the encoder's output into `saved`, and returns the text."""
    log_probs = model.decoder(encoder_output=encoded)
    t = int(length[0])
    saved["log_probs"] = log_probs[0, :t]
    hypothesis = model.decoding.ctc_decoder_predictions_tensor(log_probs, decoder_lengths=length, return_hypotheses=True)[0]
    labels = [int(i) for i in torch.as_tensor(hypothesis.y_sequence).tolist()]
    assert len(labels) == t
    saved["frame_labels"] = np.array(labels, dtype=np.int32)
    ids, _ = collapsed(labels)
    saved["ids"] = np.array(ids, dtype=np.int32)
    assert model.decoding.decode_tokens_to_str_with_strip_punctuation(ids) == hypothesis.text
    return hypothesis.text


def heard(samples):
    """The samples with `edge` zeros on either side, as ReazonSpeech's pad_audio() pads them with np.pad()."""
    return np.pad(samples, edge, mode="constant") if edge else samples


def dump_stages(path):
    """Saves the stages of the WAVE file at `path` and returns the folder they went to."""
    samples, rate = soundfile.read(path, dtype="float32")
    assert rate == sample_rate and samples.ndim == 1, f"{path} is not mono at {sample_rate} Hz"
    name = os.path.splitext(os.path.basename(path))[0]
    out = os.path.join(args.out_dir, args.model, *mode_dir, name)
    os.makedirs(out, exist_ok=True)
    saved = {"audio": samples}
    if args.speaker:
        saved["voiceprint"] = voiceprint
    # transcribe() ends with the encoder's unfreeze(), which puts it in training: dropout would run, and every
    # batch norm would update its statistics, changing the model for all that follows.
    model.eval()

    signal = torch.from_numpy(heard(samples))[None]
    features, frames = model.preprocessor(input_signal=signal, length=torch.tensor([signal.shape[1]]))
    frames = int(frames[0])
    saved["features"] = features[0, :, :frames].T

    hooked = {"layers": []}
    hooks = [model.encoder.pre_encode.register_forward_hook(lambda m, a, o: hooked.update(subsampled=o[0]))]
    hooks += [layer.register_forward_hook(lambda m, a, o: hooked["layers"].append(o)) for layer in model.encoder.layers]
    encoded, length = model.encoder(audio_signal=features, length=torch.tensor([frames]))
    for h in hooks:
        h.remove()
    t = int(length[0])
    saved["subsampled"] = hooked["subsampled"][0, :t]
    saved["layers"] = torch.stack([layer[0, :t] for layer in hooked["layers"]])
    saved["encoded"] = encoded[0, :, :t].T
    assert torch.equal(saved["layers"][-1], saved["encoded"])

    if ctc:
        text = decode_ctc(saved, encoded, length)
    else:
        text = decode_transducer(saved, encoded, length)
    for key, value in saved.items():
        array = value.detach().numpy() if isinstance(value, torch.Tensor) else np.asarray(value)
        np.save(os.path.join(out, f"{key}.npy"), np.ascontiguousarray(array).astype(np.int32 if array.dtype.kind in "iu" else np.float32))
    meta = {
        "nemo": NEMO, "model": pin, "audio": os.path.basename(path), "samples": int(samples.shape[0]),
        "seconds": samples.shape[0] / sample_rate, "edge_silence_samples": edge, "frames": frames, "encoded_frames": t,
        "mode": mode, "text": text,
    }
    if args.speaker:
        meta["speaker"] = speaker_case
    if not ctc:
        meta.update(prediction_steps=len(saved["pred_labels"]), joint_evaluations=len(saved["joint_frames"]))
    with tempfile.TemporaryDirectory() as tmp:
        official = model.transcribe([wave_file(out, tmp)], batch_size=1, verbose=False)[0].text
    assert text == official, f"the stages give {text!r}, transcribe() gives {official!r}"
    with open(os.path.join(out, "text.txt"), "w", encoding="utf-8", newline="") as f:
        f.write(text)
    json.dump(meta, open(os.path.join(out, "meta.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in meta.items() if k not in ("nemo", "model")}, ensure_ascii=False))
    return out


def decode_transducer(saved, encoded, length):
    """Saves the transducer's steps and tokens of its default decoding of the encoder's output into `saved`, and
    returns the text."""
    # The encoder's output holds frames of the features' padding after the valid ones, which NeMo 2.7's decoding
    # projects with them.
    frames_of = {}
    for i in range(encoded.shape[2]):
        frames_of.setdefault(row_key(encoded[0, :, i]), i)
    calls.update(pred=[], states={}, outputs={}, frames=frames_of, projected_frames={}, projected_steps={}, joint=[], recording=True)
    hypothesis = model.decoding.rnnt_decoder_predictions_tensor(encoder_output=encoded, encoded_lengths=length, return_hypotheses=True)[0]
    calls["recording"] = False
    saved["pred_labels"] = np.array([label for label, _, _ in calls["pred"]], dtype=np.int32)
    saved["pred_parents"] = np.array([parent for _, parent, _ in calls["pred"]], dtype=np.int32)
    saved["pred_output"] = torch.stack([g for _, _, g in calls["pred"]])
    saved["joint_frames"] = np.array([frame for frame, _, _ in calls["joint"]], dtype=np.int32)
    saved["joint_steps"] = np.array([step for _, step, _ in calls["joint"]], dtype=np.int32)
    saved["joint_output"] = torch.stack([o for _, _, o in calls["joint"]])
    ids = [int(i) for i in hypothesis.y_sequence.tolist() if i != model.decoding.blank_id]
    saved["ids"] = np.array(ids, dtype=np.int32)
    assert model.decoding.decode_tokens_to_str_with_strip_punctuation(ids) == hypothesis.text
    return hypothesis.text


def dump_times(path, out):
    """Saves the times transcribe(timestamps=True) gives for the WAVE file at `path` into the dump folder `out`."""
    hypothesis = model.transcribe([path], batch_size=1, timestamps=True, verbose=False)[0]
    blank = model.decoding.blank_id
    stamps = hypothesis.timestamp
    if ctc:
        # A CTC hypothesis of transcribe() holds the head's log-probabilities, and its timestep the frames whose label
        # is not the blank.
        ids, timestep = collapsed(torch.as_tensor(hypothesis.y_sequence).argmax(dim=-1).tolist())
    else:
        ids = [int(i) for i in hypothesis.y_sequence.tolist()]
        timestep = [int(t) for t in stamps["timestep"]]
    assert blank not in ids
    assert ids == np.load(os.path.join(out, "ids.npy")).tolist(), f"transcribe(timestamps=True) gives other ids for {path}"
    with open(os.path.join(out, "text.txt"), encoding="utf-8", newline="") as f:
        assert hypothesis.text == f.read(), f"transcribe(timestamps=True) gives another text for {path}"
    tdt = not ctc and model.decoding._is_tdt
    duration = [int(d) for d in hypothesis.token_duration] if tdt else None
    chars, words, segments = stamps["char"], stamps["word"], stamps["segment"]
    assert len(timestep) == len(chars) == len(ids) and (duration is None or len(duration) == len(ids))

    def pairs(entries, *keys):
        return [[entry[k] for k in keys] for entry in entries]

    arrays = {
        "token_timestep": np.array(timestep, dtype=np.int32),
        "token_offsets": np.array(pairs(chars, "start_offset", "end_offset"), dtype=np.int32).reshape(-1, 2),
        "token_seconds": np.array(pairs(chars, "start", "end"), dtype=np.float64).reshape(-1, 2),
        "segment_offsets": np.array(pairs(segments, "start_offset", "end_offset"), dtype=np.int32).reshape(-1, 2),
        "segment_seconds": np.array(pairs(segments, "start", "end"), dtype=np.float64).reshape(-1, 2),
    }
    if tdt:
        arrays["token_duration"] = np.array(duration, dtype=np.int32)
    for key, array in arrays.items():
        np.save(os.path.join(out, f"{key}.npy"), np.ascontiguousarray(array))
    assert all("\n" not in s["segment"] for s in segments)
    with open(os.path.join(out, "segments.txt"), "w", encoding="utf-8", newline="") as f:
        f.write("".join(s["segment"] + "\n" for s in segments))
    times = {
        "nemo": NEMO, "model": pin,
        "segment_seperators": list(model.decoding.segment_seperators), "word_seperator": model.decoding.word_seperator,
        "segment_gap_threshold": model.decoding.segment_gap_threshold, "set_by_checkpoint": set_by_checkpoint,
        "supported_punctuation": sorted(model.decoding.supported_punctuation),
        "tokenizer_type": model.decoding.tokenizer_type,
        "subsampling_factor": int(model.encoder.subsampling_factor),
        "window_stride": float(model.cfg.preprocessor.window_stride),
        "timestep": timestep, "token_duration": duration,
        "pieces": model.decoding.decode_ids_to_tokens(ids),
        "char": [dict(c, char=list(c["char"])) for c in chars], "word": words, "segment": segments,
    }
    with open(os.path.join(out, "times.json"), "w", encoding="utf-8") as f:
        # compute_ctc_timestamps() gives its offsets and times as NumPy scalars.
        json.dump(times, f, ensure_ascii=False, indent=1, default=lambda value: value.item())
    print(json.dumps({"dump": out, "tokens": len(ids), "segments": len(segments)}, ensure_ascii=False))


def wave_file(out, tmp):
    """The dump's samples as the model hears them, heard(), as a WAVE file in `tmp` for transcribe(), which reads files;
    written as 32-bit float, they read back unchanged."""
    path = os.path.join(tmp, os.path.basename(out) + ".wav")
    soundfile.write(path, heard(np.load(os.path.join(out, "audio.npy"))), sample_rate, subtype="FLOAT")
    return path


def use_decoding(strategy):
    """Switches the model to the decoding `strategy`, with the rest of the checkpoint's decoding settings."""
    cfg = copy.deepcopy(checkpoint_decoding)
    with open_dict(cfg):
        cfg.strategy = strategy
    model.change_decoding_strategy(cfg, verbose=False)


def decode(out):
    """The hypothesis of the model's decoding of the dump's encoder output, and the evaluations of the joint and the
    steps of the prediction network it took."""
    model.eval()
    encoded = torch.from_numpy(np.load(os.path.join(out, "encoded.npy"))).T[None].contiguous()
    counts = {"joint": 0, "prediction": 0}

    def counting_predict(y, *a, **k):
        counts["prediction"] += 1 if y is None else y.shape[0]
        return predict(y, *a, **k)

    def counting_joint(f, g):
        out = joint_after_projection(f, g)
        counts["joint"] += out.numel() // out.shape[-1]
        return out

    model.decoder.predict, model.joint.joint_after_projection = counting_predict, counting_joint
    try:
        hypothesis = model.decoding.rnnt_decoder_predictions_tensor(
            encoder_output=encoded, encoded_lengths=torch.tensor([encoded.shape[2]]), return_hypotheses=True)[0]
    finally:
        model.decoder.predict, model.joint.joint_after_projection = predict, joint_after_projection
    return hypothesis, counts


def ids_and_frames(hypothesis):
    """The token ids of a greedy hypothesis and the frame each was emitted on."""
    return [int(i) for i in torch.as_tensor(hypothesis.y_sequence).tolist()], [int(t) for t in torch.as_tensor(hypothesis.timestamp).tolist()]


def dump_greedy(dumps):
    """Saves NeMo's greedy decoding of each dump's encoder output, and its times, into the dump's folder greedy/."""
    use_decoding("greedy")
    assert type(model.decoding.decoding).__name__ == "GreedyRNNTInfer"
    frame_by_frame = {out: ids_and_frames(decode(out)[0]) for out in dumps}
    use_decoding("greedy_batch")
    greedy = model.decoding.decoding
    assert type(greedy).__name__ == "GreedyBatchedRNNTInfer" and greedy.loop_labels
    assert type(greedy.decoding_computer).__name__ == "GreedyBatchedRNNTLabelLoopingComputer"
    assert not greedy.decoding_computer.has_fusion_models()
    # NeMo takes greedy.max_symbols, or greedy.max_symbols_per_step where the configuration has no max_symbols.
    assert greedy.max_symbols == (checkpoint_decoding.greedy.get("max_symbols") or checkpoint_decoding.greedy.get("max_symbols_per_step"))
    outs = []
    for out in dumps:
        hypothesis, counts = decode(out)
        ids, frames = ids_and_frames(hypothesis)
        assert (ids, frames) == frame_by_frame[out], f"greedy and greedy_batch decode {out} differently"
        text = hypothesis.text
        assert model.decoding.decode_tokens_to_str_with_strip_punctuation(ids) == text
        with tempfile.TemporaryDirectory() as tmp:
            official = model.transcribe([wave_file(out, tmp)], batch_size=1, verbose=False)[0].text
        assert text == official, f"the greedy decoding of the encoder output gives {text!r}, transcribe() gives {official!r}"
        greedy_out = os.path.join(out, "greedy")
        os.makedirs(greedy_out, exist_ok=True)
        np.save(os.path.join(greedy_out, "ids.npy"), np.array(ids, dtype=np.int32))
        with open(os.path.join(greedy_out, "text.txt"), "w", encoding="utf-8", newline="") as f:
            f.write(text)
        meta = {
            "nemo": NEMO, "model": pin, "strategy": "greedy_batch", "max_symbols": int(greedy.max_symbols),
            "encoded_frames": int(np.load(os.path.join(out, "encoded.npy")).shape[0]), "tokens": len(ids),
            "prediction_steps": counts["prediction"], "joint_evaluations": counts["joint"], "text": text,
        }
        json.dump(meta, open(os.path.join(greedy_out, "meta.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(json.dumps({"dump": greedy_out, **{k: v for k, v in meta.items() if k not in ("nemo", "model")}}, ensure_ascii=False))
        outs.append(greedy_out)
    for out, greedy_out in zip(dumps, outs):
        with tempfile.TemporaryDirectory() as tmp:
            dump_times(wave_file(out, tmp), greedy_out)


def dump_texts():
    """Saves NeMo's texts of token sequences that hold byte pieces into <out dir>/<model>/texts/."""
    proto = sentencepiece_model_pb2.ModelProto()
    proto.ParseFromString(model.tokenizer.tokenizer.serialized_model_proto())
    byte_ids = {int(p.piece[3:5], 16): i for i, p in enumerate(proto.pieces) if p.type == proto.SentencePiece.BYTE}
    if len(byte_ids) != 256:
        raise SystemExit(f"{args.model}'s vocabulary has no byte pieces")
    pieces = {p.piece: i for i, p in enumerate(proto.pieces) if p.type == proto.SentencePiece.NORMAL}

    def written(text):
        return [byte_ids[b] for b in text.encode("utf-8")]

    word = model.tokenizer.text_to_ids("月の")
    marks = sorted(model.decoding.supported_punctuation)
    cases = []
    for c in (chr(i) for i in range(0x110000)):
        if c.isspace():
            cases += [word + written(c) + [pieces[m]] if m in pieces else word + written(c) + written(m) for m in marks]
            cases.append(word + written(c) + word)
    for bad in ([0xE5], [0xE5, 0xA1], [0xFF], [0x80, 0x41], [0xC0, 0xAF], [0xED, 0xA0, 0x80], [0xF4, 0x90, 0x80, 0x80]):
        cases += [[byte_ids[b] for b in bad], word + [byte_ids[b] for b in bad] + word]
    texts = [model.decoding.decode_tokens_to_str_with_strip_punctuation(ids).encode("utf-8") for ids in cases]
    out = os.path.join(args.out_dir, args.model, "texts")
    os.makedirs(out, exist_ok=True)
    arrays = {
        "ids": np.array([i for ids in cases for i in ids], dtype=np.int32),
        "id_offsets": np.cumsum([0] + [len(ids) for ids in cases]).astype(np.int32),
        "text": np.frombuffer(b"".join(texts), dtype=np.uint8),
        "text_offsets": np.cumsum([0] + [len(t) for t in texts]).astype(np.int32),
    }
    for key, array in arrays.items():
        np.save(os.path.join(out, f"{key}.npy"), array)
    json.dump({"nemo": NEMO, "model": pin, "cases": len(cases)}, open(os.path.join(out, "meta.json"), "w"), indent=1)
    print(json.dumps({"texts": out, "cases": len(cases)}))


def dump_words(dumps, vocabularies):
    """Saves Haas-ASR's recognition of each dump's encoder output with each custom vocabulary into words/<name>/."""
    import haas_asr
    from haas_asr import boosting
    from haas_asr.vocabulary import Vocabulary
    from nemo.collections.asr.parts.context_biasing import biasing_multi_model

    boosting.enable(model)
    decode = model.decoding.rnnt_decoder_predictions_tensor
    for v in vocabularies:
        vocabulary = Vocabulary.parse(v["words"], alpha=v["alpha"])
        tree = biasing_multi_model._BIASING_MODEL_CACHE[boosting._compiled(vocabulary.spellings, model.tokenizer)]
        forms = [(i, tokens) for i, s in enumerate(vocabulary.spellings) for tokens in boosting.word_forms(model.tokenizer, s)]
        for out in dumps:
            model.eval()
            encoded = torch.from_numpy(np.load(os.path.join(out, "encoded.npy"))).T[None].contiguous()
            lengths = torch.tensor([encoded.shape[2]])
            audio = np.load(os.path.join(out, "audio.npy"))
            plain = decode(encoded, lengths)[0]
            # transcribe() adds the request's tree to the decoding's models when it begins (_transcribe_on_begin()) and
            # takes it away when it ends; a decoding called directly does both itself.
            requests = boosting.requests(vocabulary, 1, model.tokenizer)
            models = model.decoding.decoding.decoding_computer.biasing_multi_model
            requests[0].biasing_cfg.add_to_multi_model(tokenizer=model.tokenizer, biasing_multi_model=models)
            try:
                boosted = decode(encoded, lengths, partial_hypotheses=requests)[0]
            finally:
                requests[0].biasing_cfg.remove_from_multi_model(biasing_multi_model=models)
            plain_text, boosted_text = plain.text.strip(), boosted.text.strip()
            speech = boosting.has_speech(audio)
            guarded = boosting.guarded(plain_text, boosted_text, vocabulary) if v["guard"] else None
            if boosted_text == plain_text or not speech:
                text = plain_text
            else:
                text = guarded if v["guard"] else boosted_text
            text = vocabulary.format(text)
            official = haas_asr.transcribe(model, [audio], vocabulary=vocabulary, guard=v["guard"])[0]
            assert text == official, f"{out}: the encoder's output gives {text!r}, transcribe() gives {official!r}"
            words_out = os.path.join(out, "words", v["name"])
            os.makedirs(words_out, exist_ok=True)
            n = tree.num_states
            saved = {
                "word_tokens": [t for _, tokens in forms for t in tokens],
                "word_offsets": np.cumsum([0] + [len(tokens) for _, tokens in forms]),
                "word_spellings": [i for i, _ in forms],
                "tree_arcs": torch.stack([tree.from_states, tree.to_states, tree.ilabels], dim=1)[: tree.num_arcs],
                "tree_weights": tree.arcs_weights[: tree.num_arcs],
                "tree_states": torch.cat([tree.start_end_arcs[:n], tree.state_order[:n, None], tree.backoff_to_states[:n, None]], dim=1),
                "tree_backoffs": tree.backoff_weights[:n],
                "plain_ids": [int(i) for i in torch.as_tensor(plain.y_sequence).tolist()],
                "boosted_ids": [int(i) for i in torch.as_tensor(boosted.y_sequence).tolist()],
            }
            for key, value in saved.items():
                array = value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else np.asarray(value)
                np.save(os.path.join(words_out, f"{key}.npy"), np.ascontiguousarray(array).astype(np.int32 if array.dtype.kind in "iu" else np.float32))
            with open(os.path.join(words_out, "spellings.txt"), "w", encoding="utf-8", newline="") as f:
                f.write("\n".join(vocabulary.spellings))
            meta = {"nemo": NEMO, "model": pin, "haas_asr": haas_asr.__version__, "vocabulary": v, "plain": plain_text,
                    "boosted": boosted_text, "has_speech": speech, "guarded": guarded, "text": text}
            json.dump(meta, open(os.path.join(words_out, "meta.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
            print(json.dumps({"dump": words_out, "plain": plain_text, "boosted": boosted_text, "text": text}, ensure_ascii=False))


def dump_stream(names, chunk, right):
    """Streams the audio of the dumps `names` as transcribe_streaming() does and saves the steps, the decoding and two
    buffers' stages under <out dir>/<model>/stream-<chunk>ms-<right>ms/."""
    from haas_asr import streaming
    from haas_asr.modes import decode_scope, use_mode

    assert pin.get("environment") == "haas" and edge == 0, "Haas-ASR's streaming is Haas's"
    ctx = streaming.window(model, chunk, right)
    per_frame = streaming.samples_per_frame(model)
    frame_ms = per_frame * 1000 // sample_rate
    folder = os.path.join(args.out_dir, args.model, f"stream-{ctx.chunk * frame_ms}ms-{ctx.right * frame_ms}ms", *mode_dir)
    model.eval()
    # The preprocessor's input and output and the encoder's output of each step, and the window's offset it ran with.
    seen = []
    hooks = [
        model.preprocessor.register_forward_hook(lambda m, a, k, o: seen.append({
            "size": int(k["input_signal"].shape[1]), "valid": int(k["length"][0]),
            "mels": o[0][0, :, :int(o[1][0])].T.clone()}), with_kwargs=True),
        model.encoder.register_forward_hook(lambda m, a, k, o: seen[-1].update(
            offset=streaming.window_of(m).offset, encoded=o[0][0, :, :int(o[1][0])].T.clone()), with_kwargs=True),
    ]
    try:
        for name in names:
            samples = np.load(os.path.join(args.out_dir, args.model, name, "audio.npy"))
            audio = torch.from_numpy(samples)[None]
            seen.clear()
            steps, hyps, state = [], None, None
            # _stream_batch() for one clip without a vocabulary, keeping the hypotheses' tokens and frames.
            with use_mode(model, mode), focus(), torch.inference_mode(), decode_scope(model, "cpu"):
                computer = streaming._decoding_computer(model)
                for encoded, to_decode, end, running, last in streaming._encoder_chunks(model, audio, torch.tensor([audio.shape[1]]), ctx):
                    chunk_hyps, state = streaming._decode_step(computer, encoded, to_decode, state, None)
                    hyps = chunk_hyps if hyps is None else hyps.merge_(chunk_hyps)
                    step = seen[len(steps)]
                    steps.append([end - step["size"], step["size"], step["valid"], step["offset"], int(to_decode[0])])
                text = streaming._texts(model, hyps, 1)[0]
            assert len(seen) == len(steps)
            speaker = torch.from_numpy(voiceprint) if args.speaker else None
            official = streaming.transcribe_streaming(model, [samples], chunk=ctx.chunk, right=ctx.right, mode=mode, speaker=speaker)[0]
            assert text == official, f"the steps give {text!r}, transcribe_streaming() gives {official!r}"
            n = int(hyps.current_lengths[0])
            ids = hyps.transcript[0, :n]
            assert model.decoding.decode_tokens_to_str_with_strip_punctuation(ids.tolist()) == text
            full = [i for i, s in enumerate(steps) if s[3] == ctx.left]
            chosen = [full[0] if full else len(steps) // 2, len(steps) - 1]
            saved = {
                "audio": samples, "steps": np.array(steps), "ids": ids, "token_frames": hyps.timestamps[0, :n],
                "buffer_steps": np.array(chosen),
                "buffer_frames": np.array([seen[i]["mels"].shape[0] for i in chosen]),
                "buffer_mels": torch.cat([seen[i]["mels"] for i in chosen]),
                "buffer_encoded": torch.cat([seen[i]["encoded"] for i in chosen]),
            }
            if args.speaker:
                saved["voiceprint"] = voiceprint
            out = os.path.join(folder, os.path.basename(os.path.normpath(name)))
            os.makedirs(out, exist_ok=True)
            for key, value in saved.items():
                array = value.detach().numpy() if isinstance(value, torch.Tensor) else np.asarray(value)
                np.save(os.path.join(out, f"{key}.npy"), np.ascontiguousarray(array).astype(np.int32 if array.dtype.kind in "iu" else np.float32))
            meta = {
                "nemo": NEMO, "model": pin, "samples": int(samples.shape[0]), "seconds": samples.shape[0] / sample_rate,
                "window": {"left": ctx.left, "chunk": ctx.chunk, "right": ctx.right}, "chunk_size_ms": ctx.chunk * frame_ms,
                "right_context_ms": ctx.right * frame_ms, "mode": mode, "steps": len(steps), "text": text,
            }
            if args.speaker:
                meta["speaker"] = speaker_case
            with open(os.path.join(out, "text.txt"), "w", encoding="utf-8", newline="") as f:
                f.write(text)
            json.dump(meta, open(os.path.join(out, "meta.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
            print(json.dumps({"dump": out, "steps": len(steps), "tokens": n, "text": text}, ensure_ascii=False))
    finally:
        for h in hooks:
            h.remove()


def dump_stream_words(names, chunk, right, vocabularies):
    """Streams the audio of the stream dumps `names` with each custom vocabulary as a StreamSession does and saves each
    step's decodings and settled text into words/<name>/ of the dump, and the joint's evaluations of the two decodings
    into words/joint/ and words/<name>/boosted.npy."""
    import haas_asr
    from haas_asr import boosting, streaming
    from haas_asr.vocabulary import Vocabulary

    assert pin.get("environment") == "haas" and edge == 0, "Haas-ASR's streaming is Haas's"
    ctx = streaming.window(model, chunk, right)
    frame_ms = streaming.samples_per_frame(model) * 1000 // sample_rate
    folder = os.path.join(args.out_dir, args.model, f"stream-{ctx.chunk * frame_ms}ms-{ctx.right * frame_ms}ms", *mode_dir)
    speaker = torch.from_numpy(voiceprint) if args.speaker else None
    # Every call of the guards, in order: the decodings it settles, whether there was speech, and the text after it.
    calls = []
    update, finish = boosting.StreamGuard.update, boosting.StreamGuard.finish

    def recorded(method, last):
        def call(self, plain, boosted, speech):
            text = method(self, plain, boosted, speech)
            calls.append({"plain": plain, "boosted": boosted, "speech": bool(speech), "last": last, "text": text})
            return text
        return call

    # The encoder's output of each buffer, by its samples and window, computed once for every vocabulary, and that of
    # each step of the first session, in order.
    encoded, heard = {}, []
    encode_buffer = streaming._encode_buffer
    # What a session's decodings compute, recorded while `on`, rows told apart by their bytes as the stages' wrappers
    # tell them: the frame of each encoder row the step's buffer gives, counted over the frames the steps decode one after
    # another (from `base`, the frames the steps before decoded); the projected rows' frames and prediction outputs; each
    # call of the prediction network by its row, state and label, with its output and the state it leaves; and the
    # joint's output of each row at each frame and prediction output, with the first pair each row evaluates. Each step
    # decodes a batch of two rows, without the words and then with them. The rows are kept apart, since the two rows of
    # a batch round otherwise: the same output of the prediction network can come with states that differ in the last
    # bit.
    seen = {"on": False}

    def cached(m, samples, valid, left_frames, window):
        key = (samples.detach().cpu().numpy().tobytes(), tuple(valid.tolist()), left_frames, window)
        if key not in encoded:
            encoded[key] = encode_buffer(m, samples, valid, left_frames, window)
        if heard is not None:
            heard.append(encoded[key][0][0])
        if seen["on"]:
            for i, row in enumerate(encoded[key][0][0]):
                seen["frame"][row_key(row)] = seen["base"] + i
            seen["base"] += int(decoded[seen["step"]])
            seen["step"] += 1
        return encoded[key]

    def seen_project_encoder(f):
        out = project_encoder(f)
        if seen["on"]:
            for x, p in zip(f.reshape(-1, f.shape[-1]), out.reshape(-1, out.shape[-1])):
                seen["projected_frame"][row_key(p)] = seen["frame"][row_key(x)]
        return out

    def seen_predict(y, state, *a, **k):
        out = predict(y, state, *a, **k)
        if seen["on"]:
            for r in range(y.shape[0]):
                before = row_key(torch.cat([s[:, r] for s in state])) if state is not None else None
                after = row_key(torch.cat([s[:, r] for s in out[1]]))
                output = out[0][r, 0].clone()
                seen["predict"][(r, before, int(y[r, 0]))] = row_key(output)
                seen["output"][row_key(output)] = output
                seen["state"][(r, row_key(output))] = after
        return out

    def seen_project_prednet(g):
        out = project_prednet(g)
        if seen["on"]:
            for x, p in zip(g.reshape(-1, g.shape[-1]), out.reshape(-1, out.shape[-1])):
                seen["projected_output"][row_key(p)] = row_key(x)
        return out

    def seen_joint(f, g):
        out = joint_after_projection(f, g)
        if seen["on"]:
            f, g, o = f.reshape(-1, f.shape[-1]), g.reshape(-1, g.shape[-1]), out.reshape(-1, out.shape[-1])
            for r in range(o.shape[0]):
                pair = (seen["projected_frame"][row_key(f[r])], seen["projected_output"][row_key(g[r])])
                # A row the decoding has passed is evaluated again at its last frame, after it was there.
                seen["joint"].setdefault((r, *pair), o[r].clone())
                if seen["first"][r] is None:
                    seen["first"][r] = pair
        return out

    class Table:
        """Tensors told apart by their bytes, each kept once, in the order they came."""

        def __init__(self):
            self.index, self.tensors = {}, []

        def add(self, key, tensor):
            if key not in self.index:
                self.index[key] = len(self.tensors)
                self.tensors.append(tensor)
            return self.index[key]

    def evaluations(computer, hyps, r, frames, outputs, joints):
        """The evaluations of the joint row `r`'s decoding took, in order, from frame 0 through the frames of every
        step: the frame, the prediction output's index in `outputs` and the joint output's index in `joints`, each added
        there where new, and the label the decoding took there, the blank or the token it emitted. The path follows
        TDT's greedy decoding over the joint outputs recorded, each label the argmax of the tokens and the blank, a
        token's being the one the decoding emitted, which the words may have chosen, and each duration the argmax of
        the durations, and is asserted to emit the decoding's tokens on their frames. The session's hypotheses keep no
        durations."""
        n = int(hyps.current_lengths[r])
        ids, at = hyps.transcript[r, :n].tolist(), hyps.timestamps[r, :n].tolist()
        blank, durations, max_symbols = computer._blank_index, computer.durations.tolist(), computer.max_symbols
        t, output = seen["first"][r]
        assert t == 0, f"row {r}'s first evaluation is at frame {t}"
        path, emitted, on_frame, last_frame = [], 0, 0, -1
        while t < frames:
            joint = seen["joint"][(r, t, output)]
            label = int(joint[:blank + 1].argmax())
            duration = durations[int(joint[blank + 1:].argmax())]
            if label != blank:
                assert emitted < n and at[emitted] == t, (r, t, emitted)
                assert r == 1 or ids[emitted] == label
                label = ids[emitted]
            path.append((t, outputs.add(output, seen["output"][output]), joints.add(row_key(joint), joint), label))
            if label == blank:
                t += max(duration, 1)
                continue
            output = seen["predict"][(r, seen["state"][(r, output)], label)]
            emitted += 1
            on_frame = on_frame + 1 if t == last_frame else 1
            last_frame = t
            t += duration
            if max_symbols is not None and duration == 0 and on_frame >= max_symbols:
                t += 1
        assert emitted == n, f"row {r}'s path emits {emitted} of its {n} tokens"
        return np.array(path, dtype=np.int32).reshape(-1, 4)

    boosting.StreamGuard.update, boosting.StreamGuard.finish = recorded(update, False), recorded(finish, True)
    streaming._encode_buffer = cached
    model.decoder.predict, model.joint.project_encoder, model.joint.project_prednet, model.joint.joint_after_projection = (
        seen_predict, seen_project_encoder, seen_project_prednet, seen_joint)
    try:
        for name in names:
            dump = os.path.join(folder, os.path.basename(os.path.normpath(name)))
            assert os.path.isfile(os.path.join(dump, "steps.npy")), f"{dump} holds no stream of --stream; dump it first"
            samples = np.load(os.path.join(dump, "audio.npy"))
            decoded = np.load(os.path.join(dump, "steps.npy"))[:, 4]
            encoded.clear()
            heard = []
            # The joint outputs and prediction outputs of every decoding of the dump, each once, by its bytes.
            outputs, joints = Table(), Table()
            for v in vocabularies:
                vocabulary = Vocabulary.parse(v["words"], alpha=v["alpha"])
                calls.clear()
                seen.update(on=True, base=0, step=0, frame={}, projected_frame={}, predict={}, output={}, state={}, projected_output={},
                            joint={}, first=[None, None])
                session = streaming.StreamSession(model, chunk=ctx.chunk, right=ctx.right, mode=mode, speaker=speaker, vocabulary=vocabulary,
                                                  guard=v["guard"])
                for at in range(0, len(samples), session.chunk):
                    session.push(samples[at:at + session.chunk])
                    while session.ready():
                        session.step()
                text = session.flush()
                seen["on"] = False
                assert seen["step"] == len(decoded), f"{dump}: the session took {seen['step']} steps, --stream {len(decoded)}"
                paths = [evaluations(session._computer, session._hyps, r, int(decoded.sum()), outputs, joints) for r in (0, 1)]
                if heard is not None:
                    assert len(heard) == len(decoded), f"{dump}: the session took {len(heard)} steps, --stream {len(decoded)}"
                    frames = torch.cat([e[:n] for e, n in zip(heard, decoded)]).numpy()
                    os.makedirs(os.path.join(dump, "words"), exist_ok=True)
                    np.save(os.path.join(dump, "words", "encoded.npy"), np.ascontiguousarray(frames, dtype=np.float32))
                    heard = None
                steps = list(calls)
                assert steps and steps[-1]["last"] and steps[-1]["text"] == text
                calls.clear()
                official = streaming.transcribe_streaming(model, [samples], chunk=ctx.chunk, right=ctx.right, mode=mode, speaker=speaker,
                                                          vocabulary=vocabulary, guard=v["guard"])[0]
                assert text == official, f"{dump}: the session gives {text!r}, transcribe_streaming() gives {official!r}"
                assert calls == steps, f"{dump}: transcribe_streaming() settles otherwise than the session"
                words_out = os.path.join(dump, "words", v["name"])
                os.makedirs(words_out, exist_ok=True)
                np.save(os.path.join(words_out, "plain.npy"), paths[0])
                np.save(os.path.join(words_out, "boosted.npy"), paths[1])
                meta = {"nemo": NEMO, "model": pin, "haas_asr": haas_asr.__version__, "vocabulary": v, "alpha": vocabulary.alpha,
                        "window": {"left": ctx.left, "chunk": ctx.chunk, "right": ctx.right}, "mode": mode, "steps": steps, "text": text}
                json.dump(meta, open(os.path.join(words_out, "meta.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
                print(json.dumps({"dump": words_out, "steps": len(steps), "evaluations": [len(p) for p in paths], "text": text},
                                 ensure_ascii=False), flush=True)
            joint_out = os.path.join(dump, "words", "joint")
            os.makedirs(joint_out, exist_ok=True)
            for key, table in (("pred_output", outputs), ("joint_output", joints)):
                np.save(os.path.join(joint_out, f"{key}.npy"), np.ascontiguousarray(torch.stack(table.tensors).numpy(), dtype=np.float32))
            print(json.dumps({"dump": joint_out, "prediction_outputs": len(outputs.tensors), "joint_outputs": len(joints.tensors)}), flush=True)
    finally:
        boosting.StreamGuard.update, boosting.StreamGuard.finish = update, finish
        streaming._encode_buffer = encode_buffer
        model.decoder.predict, model.joint.project_encoder, model.joint.project_prednet, model.joint.joint_after_projection = (
            predict, project_encoder, project_prednet, joint_after_projection)


# The times come from transcribe() as it runs without the recording wrappers, and after the stages of every file, since
# transcribe(timestamps=True) changes the model's decoding for good.
with focus():
    outs = [] if args.times or args.greedy or args.texts or args.words or args.stream else [dump_stages(path) for path in args.audio]
if not ctc:
    model.decoder.predict, model.joint.project_encoder, model.joint.project_prednet, model.joint.joint_after_projection = (
        predict, project_encoder, project_prednet, joint_after_projection)
if args.stream:
    root = os.path.join(args.out_dir, args.model)
    names = args.audio or sorted(d for d in os.listdir(root) if os.path.isfile(os.path.join(root, d, "audio.npy")))
    if args.words:
        dump_stream_words(names, *(int(n) for n in args.stream.split(",")), json.load(open(args.words, encoding="utf-8")))
    else:
        dump_stream(names, *(int(n) for n in args.stream.split(",")))
elif args.texts:
    dump_texts()
elif args.times or args.greedy or args.words:
    root = os.path.join(args.out_dir, args.model)
    dumps = sorted(os.path.join(root, d) for d in os.listdir(root) if os.path.isfile(os.path.join(root, d, "audio.npy")))
    assert dumps, f"no dump of this script is under {root}"
    if args.words:
        assert pin.get("environment") == "haas" and edge == 0, "Haas-ASR's custom vocabulary is Haas's"
        dump_words(dumps, json.load(open(args.words, encoding="utf-8")))
    elif args.greedy:
        dump_greedy(dumps)
    else:
        outs = dumps
for out in outs:
    with focus(), tempfile.TemporaryDirectory() as tmp:
        dump_times(wave_file(out, tmp), out)
