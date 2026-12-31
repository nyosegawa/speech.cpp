"""Speaks OpenAI's Realtime transcription to `speech serve` over the WebSocket at /v1/realtime, the way a client of OpenAI's
API does, with the standard library alone: the session.created and session.updated of a transcription session, an
event written in two pieces 350 ms apart, two
commits of 24000 Hz PCM appended in pieces, each committed in order and transcribed into deltas that only add text and
the completed of the text, the languages and the duration of the same samples sent as a WAV file of that rate, a
cleared buffer, a commit with transcription null left untranscribed, an error event for each member and value it does
not take with the client's event_id, a session.update that changes only the members it gives, OpenAI's keywords with
speech.cpp's own keywords_alpha and keywords_guard (a commit transcribed with them as the file with the same fields and a
value out of range refused, or their refusal by a model that does not take them), the bound on the audio a
session holds before it is transcribed, two commits and an HTTP request run in the order they arrived, a client gone
while its commit is transcribed, and the refusals of the upgrade: another model, another query member, another Origin
and another Host. The deltas of every item join into its completed text, or stop where the text does not go on from
what they gave before the commit; a request that streams (Nemotron 3.5 ASR Streaming, or Haas-ja-v1.5 given
--chunk-size-ms after --) gives a beginning of the text. As someone speaks: deltas of a commit
appended in real time before it is committed, its text that of its samples as a file, and a reading under way stopped
by the commit, or for a request that streams nothing read again; with turn_detection server_vad, the dumps joined with silences and appended in pieces
of 20 ms cut into the regions of the speech that speech vad finds on the CPU, padded as transcription by regions pads
them (region_cut.py), each with its speech_started and speech_stopped at the region's bounds, its commit and its
completed with the text of the region's samples sent as a WAV file, all of them joined into the text of chunking_strategy
with the same values; each region committed once silence_duration_ms has followed its speech; deltas of an utterance
appended in real time before its commit, and each utterance of it completed with the text of its region as a file, with
the deltas of a request that streams a beginning of the text unless the longest region cut the utterance's region; a
commit and a clear while speech is under way; minutes of silence held within the bound; server_vad's refusals, on a server without a detection model too; and a detection flag given to the server (--threshold) as turn
detection's default, before OpenAI's, with a session's own member kept.

usage: python3 checks/smoke/server_realtime_smoke.py <speech> <recognition.gguf> <detection.gguf> <dump folder>... [-- serve options...]
"""

import array
import base64
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time

import region_cut
from server_client import Server, expect_error
from worker_client import joined_transcript, keywords_timed, read_npy

args = sys.argv[1:]
options = args[args.index("--") + 1:] if "--" in args else []
args = args[:args.index("--")] if "--" in args else args
if len(args) < 4:
    raise SystemExit("usage:" + __doc__.split("usage:")[1].rstrip())
speech, model, vad, *dumps = args
ORIGIN = "http://localhost:5173"

# A server without a detection model refuses server_vad, saying to give it one.
alone = Server(speech, [model, *options])
ws = alone.websocket("/v1/realtime")
assert ws.event()["type"] == "session.created"
ws.send({"type": "session.update", "event_id": "vad", "session": {"type": "transcription", "audio": {"input": {"turn_detection": {"type": "server_vad"}}}}})
refused = ws.event()
assert refused["type"] == "error" and refused["error"]["param"] == "session.audio.input.turn_detection" and "silero-vad" in refused["error"]["message"], refused
ws.close()
assert alone.stop() == b""
print(f"realtime server_vad on a server without a detection model: error {refused['error']['code']}: {refused['error']['message'][:80]}")

# The detection options given to the server as flags are turn detection's defaults, before OpenAI's, and a session's own
# member wins.
tuned = Server(speech, [model, vad, *options, "--threshold", "0.7"])
ws = tuned.websocket("/v1/realtime")
assert ws.event()["type"] == "session.created"
for given, threshold in (({"type": "server_vad"}, 0.7), ({"type": "server_vad", "threshold": 0.4}, 0.4)):
    ws.send({"type": "session.update", "session": {"type": "transcription", "audio": {"input": {"turn_detection": given}}}})
    turns = ws.event()["session"]["audio"]["input"]["turn_detection"]
    assert turns == {"type": "server_vad", "threshold": threshold, "prefix_padding_ms": 300, "silence_duration_ms": 500}, turns
ws.close()
tuned.stop()
print("realtime server_vad on a server given --threshold 0.7: its threshold 0.7 with OpenAI's other defaults, and a session's 0.4 kept")

server = Server(speech, [model, vad, "--cors-origin", ORIGIN, *options])
transcribe = server.transcribe
info = json.loads(server.call("GET", "/v1/models")[2])["data"][0]["speech"]
assert info["task"] == "recognition", info["task"]
rate = info["sample_rate"]

# OpenAI's Realtime transcription at /v1/realtime: 16-bit PCM at 24000 Hz, which the server resamples to the model's
# rate as it does a WAV file of that rate, so a commit's text is that of the same samples sent as a file.
def pcm24(samples):
    n = len(samples) * 24000 // rate
    out = []
    for i in range(n):
        at = i * rate / 24000
        j = int(at)
        x = samples[j] + (samples[min(j + 1, len(samples) - 1)] - samples[j]) * (at - j)
        out.append(max(-32768, min(32767, round(x * 32768))))
    return array.array("h", out).tobytes()

def wav24(pcm):
    return (b"RIFF" + struct.pack("<I", 36 + len(pcm)) + b"WAVEfmt " + struct.pack("<IHHIIHH", 16, 1, 1, 24000, 48000, 2, 16)
            + b"data" + struct.pack("<I", len(pcm)) + pcm)

def appended(ws, pcm, piece=9600):
    for at in range(0, len(pcm), piece):
        ws.send({"type": "input_audio_buffer.append", "audio": base64.b64encode(pcm[at:at + piece]).decode()})

def realtime_error(ws, code, param, what, event_id=None):
    e = ws.event()
    assert e["type"] == "error" and e["error"]["code"] == code and e["error"]["param"] == param and e["error"]["event_id"] == event_id, (what, e)
    assert e["error"]["type"] == "invalid_request_error" and e["error"]["message"] and e["event_id"].startswith("event_"), e
    print(f"realtime {what}: error {code} ({param}) as expected: {e['error']['message'][:80]}")

def session(transcription, turn_detection=None, **members):
    return {"type": "session.update", **members, "session": {"type": "transcription", "audio": {"input": {
        "format": {"type": "audio/pcm", "rate": 24000}, "transcription": transcription, "turn_detection": turn_detection}}}}

name = info["name"]
# A request that streams (of a model with a default chunk_size_ms, or one the server is given) gives each utterance's
# deltas from a stream whose end completes it: Nemotron 3.5 ASR Streaming, and Haas-ja-v1.5 with --chunk-size-ms.
chunk = next((o for o in info["options"] if o["name"] == "chunk_size_ms"), None)
streams = chunk is not None and ("default" in chunk or any(o.startswith("--chunk-size-ms") for o in options))
# A stream by beam search settles a token once every hypothesis has it, which may first be at the end of the audio.
late = streams and any(o["name"] == "beam_size" for o in info["options"]) and "greedy" not in options


def deltas_join(mine, text, cut=False):
    """Asserts that the deltas of an item's events join into its completed text, or where the text does not go on from
    what they gave before its commit, stop there; for a request that streams, that they gave a beginning of it, unless
    the longest region `cut` the item's region (region_cut.cut_by_longest()). The deltas given before the commit."""
    kinds = [e["type"] for e in mine]
    at = kinds.index("input_audio_buffer.committed") if "input_audio_buffer.committed" in kinds else len(mine)
    said = "".join(e["delta"] for e in mine[:at] if e["type"].endswith(".delta"))
    joined = "".join(e["delta"] for e in mine if e["type"].endswith(".delta"))
    assert joined == (text if text.startswith(said) else said), (said, joined, text)
    assert not streams or cut or text.startswith(said), (said, text)
    return said


pcms = [pcm24(read_npy(os.path.join(d, "audio.npy"))) for d in (dumps * 2)[:2]]
wants = []
for pcm in pcms:
    status, _, body = transcribe([("response_format", "verbose_json")], [("file", "x.wav", wav24(pcm))])
    verbose = json.loads(body)
    wants.append((verbose["text"], verbose.get("language", "").split(",") if verbose.get("language") else []))
ws = server.websocket(f"/v1/realtime?model={name}")
created = ws.event()
assert created["type"] == "session.created" and created["event_id"].startswith("event_"), created
configured = created["session"]
assert configured["type"] == "transcription" and configured["object"] == "realtime.transcription_session" and configured["id"], configured
assert configured["audio"]["input"] == {"format": {"type": "audio/pcm", "rate": 24000}, "transcription": {"model": name, "language": None},
                                        "noise_reduction": None, "turn_detection": None, "diarization": None}, configured
ws.send(session({"model": name}))
updated = ws.event()
assert updated["type"] == "session.updated" and updated["session"] == configured, updated
# An event whose frame arrives in two pieces 350 ms apart is read whole: the connection waits for the rest of a message.
ws.send_split({"type": "input_audio_buffer.clear"}, 0.35)
assert ws.event()["type"] == "input_audio_buffer.cleared", "an event written in two pieces was not answered"
print("realtime: an event written in two pieces 350 ms apart, answered")
# Two commits in a row, each of its appends: both are committed at once, the second after the first, and each is
# transcribed in turn into one delta and its completed with the duration.
items = []
for pcm in pcms:
    appended(ws, pcm)
    ws.send({"type": "input_audio_buffer.commit"})
events = []
while sum(e["type"].endswith(".completed") for e in events) < len(pcms):
    events.append(ws.event())
committed = [e for e in events if e["type"] == "input_audio_buffer.committed"]
items = [e["item_id"] for e in committed]
assert [e["previous_item_id"] for e in committed] == [None, items[0]] and len(set(items)) == 2, committed
for item, pcm, (text, languages) in zip(items, pcms, wants):
    mine = [e for e in events if e.get("item_id") == item]
    deltas, done = [e for e in mine if e["type"] != "input_audio_buffer.committed"][:-1], mine[-1]
    assert all(d["type"].endswith(".delta") and d["delta"] and d["content_index"] == 0 for d in deltas), mine
    # The deltas join into the final text; a stream may give some before the commit.
    deltas_join(mine, text)
    assert done["type"] == "conversation.item.input_audio_transcription.completed" and done["transcript"] == text, done
    assert done["usage"] == {"type": "duration", "seconds": len(pcm) / 2 / 24000} and done["content_index"] == 0, done
    assert [x["code"] for x in done.get("languages", [])] == languages and done["stop"] == "complete", done
assert [e["type"] for e in events].index("conversation.item.input_audio_transcription.completed") > [e["type"] for e in events].index(
    "input_audio_buffer.committed"), events
print(f"realtime: session.created and session.updated as configured, two commits committed in order and transcribed as their "
      f"samples sent as a 24000 Hz file: {wants[0][0][:40]!r}")
# A buffer cleared leaves nothing to commit; a session that transcribes nothing commits without transcribing.
appended(ws, pcms[0][:4800])
ws.send({"type": "input_audio_buffer.clear"})
assert ws.event()["type"] == "input_audio_buffer.cleared"
ws.send({"type": "input_audio_buffer.commit", "event_id": "empty"})
realtime_error(ws, "input_audio_buffer_commit_empty", None, "commit of a cleared buffer", "empty")
ws.send(session(None))
assert ws.event()["session"]["audio"]["input"]["transcription"] is None
appended(ws, pcms[0])
ws.send({"type": "input_audio_buffer.commit"})
assert ws.event()["type"] == "input_audio_buffer.committed"
ws.send({"type": "input_audio_buffer.clear"})
assert ws.event()["type"] == "input_audio_buffer.cleared", "a session with transcription null transcribed a commit"
ws.send(session({"model": name, "language": info["languages"][0]}))
assert ws.event()["session"]["audio"]["input"]["transcription"]["language"] == info["languages"][0]
print("realtime: a cleared buffer, and a commit with transcription null, which is committed and not transcribed")
# A session.update changes only the members it gives, and a member given as null takes its value away.
ws.send({"type": "session.update", "session": {"type": "transcription", "audio": {"input": {"transcription": {"model": name}}}}})
kept = ws.event()["session"]["audio"]["input"]["transcription"]
assert kept == {"model": name, "language": info["languages"][0]}, kept
ws.send({"type": "session.update", "session": {"type": "transcription", "audio": {"input": {"transcription": {"language": None}}}}})
kept = ws.event()["session"]["audio"]["input"]["transcription"]
assert kept == {"model": name, "language": None}, kept
print("realtime: a session.update of the model alone keeps the language, and a language of null takes it away")


def outcome(ws):
    """The completed or failed of the commit sent last, past its committed and deltas."""
    while True:
        e = ws.event()
        if e["type"].endswith((".completed", ".failed")):
            return e


# OpenAI's keywords, with speech.cpp's own keywords_alpha and keywords_guard: a model that takes them transcribes a commit
# with them as the same samples sent as a file with the same fields, a session.update without them keeps them, one with a
# value out of range is refused, and null takes each away; a model that does not take them refuses the session.update.
# The vocabulary is one of the first dump's words/ (reference/fastconformer/dump.py --words) that changes its text, where
# it has one.
metas = []
folder = os.path.join(dumps[0], "words")
for vocabulary in sorted(os.listdir(folder)) if os.path.isdir(folder) else []:
    with open(os.path.join(folder, vocabulary, "meta.json"), encoding="utf-8") as f:
        metas.append(json.load(f))
v = ([m for m in metas if m["text"] != m["plain"]] or metas or [{"vocabulary": {"words": ["Haas=ハース"], "alpha": 2.0, "guard": True}}])[0]["vocabulary"]
keywords = {"keywords": v["words"], "keywords_alpha": v["alpha"], "keywords_guard": v["guard"]}
at = "session.audio.input.transcription."
takes = {o["name"] for o in info["options"]}
if keywords_timed(takes):
    # A model that takes keywords alone, without readings or a guard.
    keywords = {"keywords": ["ハース", "AI"], "keywords_alpha": 2.0}
if "keywords" in takes:
    ws.send(session({"model": name, **keywords}))
    assert ws.event()["session"]["audio"]["input"]["transcription"] == {"model": name, "language": None, **keywords}
    appended(ws, pcms[0])
    ws.send({"type": "input_audio_buffer.commit"})
    done = outcome(ws)
    fields = [("keywords[]", k) for k in keywords["keywords"]] + [(k, json.dumps(v)) for k, v in keywords.items() if k != "keywords"]
    status, _, body = transcribe(fields, [("file", "x.wav", wav24(pcms[0]))])
    # A request that streams (with a chunk_size_ms the server is given) streams the file and each live utterance alike.
    assert status == 200, body
    filed = json.loads(body)["text"]
    assert done["type"] == "conversation.item.input_audio_transcription.completed" and done["transcript"] == filed, (done, body)
    ws.send(session({"model": name}))
    assert ws.event()["session"]["audio"]["input"]["transcription"] == {"model": name, "language": None, **keywords}
    ws.send(session({"model": name, "keywords_alpha": 0}, event_id="alpha"))
    realtime_error(ws, "unsupported_value", at + "keywords_alpha", "a keywords_alpha out of its range", "alpha")
    ws.send(session({"model": name, **dict.fromkeys(keywords)}))
    assert ws.event()["session"]["audio"]["input"]["transcription"] == {"model": name, "language": None}
    appended(ws, pcms[0])
    ws.send({"type": "input_audio_buffer.commit"})
    plain = outcome(ws)
    assert plain["type"].endswith(".completed") and plain["transcript"] == wants[0][0], plain
    print(f"realtime: {len(keywords['keywords'])} keywords transcribed as the file with the same fields" + (", streamed" if streams else "") +
          f", {'another text than' if filed != wants[0][0] else 'the same text as'} without them ({filed[:30]!r})" +
          ", kept by a session.update without them and taken away by null")
else:
    ws.send(session({"model": name, **keywords}, event_id="keywords"))
    realtime_error(ws, "unsupported_parameter", at + "keywords", "keywords to a model that does not take them", "keywords")
for event, code, param, what in (
        (session({"model": name}) | {"session": {"type": "realtime"}}, "unsupported_value", "session.type", "a conversation session"),
        (session({"model": name}, {"type": "semantic_vad"}), "unsupported_value", "session.audio.input.turn_detection.type", "semantic_vad"),
        (session({"model": name}, {"threshold": 0.5}), "missing_required_parameter", "session.audio.input.turn_detection.type",
         "turn_detection without its type"),
        (session({"model": name}, {"type": "server_vad", "create_response": True}), "unsupported_parameter",
         "session.audio.input.turn_detection.create_response", "create_response"),
        (session({"model": name}, {"type": "server_vad", "interrupt_response": False}), "unsupported_parameter",
         "session.audio.input.turn_detection.interrupt_response", "interrupt_response"),
        (session({"model": name}, {"type": "server_vad", "idle_timeout_ms": 6000}), "unsupported_parameter",
         "session.audio.input.turn_detection.idle_timeout_ms", "idle_timeout_ms"),
        (session({"model": name}, {"type": "server_vad", "eagerness": "low"}), "unknown_parameter",
         "session.audio.input.turn_detection.eagerness", "a member of semantic_vad"),
        (session({"model": name}, {"type": "server_vad", "threshold": "high"}), "invalid_type", "session.audio.input.turn_detection.threshold",
         "a threshold that is no number"),
        (session({"model": name}, {"type": "server_vad", "threshold": 2}), "unsupported_value", "session.audio.input.turn_detection.threshold",
         "a threshold above 1"),
        (session({"model": name}, {"type": "server_vad", "silence_duration_ms": 0.5}), "invalid_type",
         "session.audio.input.turn_detection.silence_duration_ms", "a silence with a fraction"),
        (session({"model": name}, {"type": "server_vad", "prefix_padding_ms": -1}), "unsupported_value",
         "session.audio.input.turn_detection.prefix_padding_ms", "a negative padding"),
        (session({"model": "gpt-4o-transcribe"}), "model_not_found", "session.audio.input.transcription.model", "another model"),
        (session({"model": name, "language": "zz"}), "unsupported_value", "session.audio.input.transcription.language", "a language"),
        (session({"model": name, "languages": ["ja", "en"]}), "unsupported_value", "session.audio.input.transcription.languages",
         "two languages"),
        (session({"model": name, "delay": "low"}), "unsupported_parameter", "session.audio.input.transcription.delay", "delay"),
        (session({"model": name, "keywords": "Haas"}), "invalid_type", "session.audio.input.transcription.keywords", "keywords that are no array"),
        (session({"model": name, "keywords": ["Haas", 1]}), "invalid_type", "session.audio.input.transcription.keywords",
         "a keyword that is no text"),
        (session({"model": name, "keywords": ["Haas\nAIモデル"]}), "invalid_value", "session.audio.input.transcription.keywords",
         "a keyword of two lines"),
        (session({"model": name, "keywords_guard": "yes"}), "invalid_type", "session.audio.input.transcription.keywords_guard",
         "a keywords_guard that is no boolean"),
        ({"type": "session.update", "session": {"type": "transcription", "audio": {"input": {"noise_reduction": {"type": "near_field"}}}}},
         "unsupported_value", "session.audio.input.noise_reduction", "noise reduction without an enhancement model"),
        ({"type": "session.update", "session": {"type": "transcription", "audio": {"input": {"format": {"type": "audio/pcmu"}}}}},
         "unsupported_value", "session.audio.input.format.type", "G.711"),
        ({"type": "session.update", "session": {"type": "transcription", "audio": {"input": {"format": {"type": "audio/pcm", "rate": 16000}}}}},
         "invalid_value", "session.audio.input.format.rate", "16000 Hz"),
        ({"type": "session.update", "session": {"type": "transcription", "include": ["item.input_audio_transcription.logprobs"]}},
         "unsupported_value", "session.include", "logprobs"),
        ({"type": "session.update", "session": {"type": "transcription", "model": name}}, "unknown_parameter", "session.model",
         "a member of a conversation session"),
        ({"type": "session.update"}, "missing_required_parameter", "session", "no session"),
        ({"type": "input_audio_buffer.append", "audio": "not base64!"}, "invalid_value", "audio", "audio that is not base64"),
        ({"type": "input_audio_buffer.append", "audio": base64.b64encode(b"abc").decode()}, "invalid_value", "audio", "an odd byte"),
        ({"type": "input_audio_buffer.append"}, "missing_required_parameter", "audio", "no audio"),
        ({"type": "response.create"}, "unsupported_value", "type", "response.create"),
        ({"type": "input_audio_buffer.clear", "item_id": "x"}, "unknown_parameter", "item_id", "a member clear does not have"),
        ({"event_id": "x"}, "missing_required_parameter", "type", "no type")):
    ws.send(event | {"event_id": event.get("event_id", "e-" + what)})
    realtime_error(ws, code, param, what, event.get("event_id", "e-" + what))
ws.send("{not json")
realtime_error(ws, "invalid_json", None, "a message that is not JSON")
ws.send_binary(b"\0\0")
realtime_error(ws, "invalid_value", None, "a binary message")
ws.send({"type": "input_audio_buffer.clear"})
assert ws.event()["type"] == "input_audio_buffer.cleared", "the session did not go on after its errors"
# The audio a session holds before it is transcribed, buffered or committed, is bounded: an append past the bound is an
# error event and keeps nothing of itself, the buffer before it stays whole, and a commit that waits or runs counts until
# its transcription ends.
piece = b"\0" * (1 << 20)


def past_deltas():
    """The next event that is no delta of the readings of the buffer as it grows: a model can read words into silence, as
    reazonspeech-v2 on Vulkan read 23 MiB of zeros as ピンポン (RTX 2080, 2026-10-08) and chibi-asr-v2 2 s as あっ！."""
    e = ws.event()
    while e["type"] == "conversation.item.input_audio_transcription.delta":
        e = ws.event()
    return e


def fill(limit_pieces):
    """Appends pieces of a mebibyte until an append is refused, each followed by an event that is always refused; the
    number of pieces taken, or None when none was refused."""
    for k in range(limit_pieces):
        ws.send({"type": "input_audio_buffer.append", "event_id": f"a{k}", "audio": base64.b64encode(piece).decode()})
        ws.send({"type": "no.such.event", "event_id": f"p{k}"})
        e = past_deltas()
        if e["error"]["event_id"] == f"a{k}":
            assert e["error"]["param"] == "audio" and e["error"]["code"] == "input_audio_buffer_full", e
            assert past_deltas()["error"]["event_id"] == f"p{k}"
            return k
        assert e["error"]["event_id"] == f"p{k}", e
    return None


taken = fill(512)
assert taken, "512 MiB of audio appended without a commit were all taken"
ws.send({"type": "input_audio_buffer.commit"})
assert past_deltas()["type"] == "input_audio_buffer.committed"
done = ws.event()
while not done["type"].endswith((".completed", ".failed")):
    done = ws.event()
assert done["type"].endswith(".completed") and done["usage"]["seconds"] == taken * (1 << 20) / 2 / 24000, done
ws.send({"type": "input_audio_buffer.clear"})
assert ws.event()["type"] == "input_audio_buffer.cleared"
appended(ws, piece * (taken * 3 // 5), 1 << 20)
ws.send({"type": "input_audio_buffer.commit"})
assert past_deltas()["type"] == "input_audio_buffer.committed"
assert fill(taken) == taken - taken * 3 // 5, "a commit that waits or runs did not count toward the bound"
while not ws.event()["type"].endswith(".completed"):
    pass
ws.send({"type": "input_audio_buffer.clear"})
assert ws.event()["type"] == "input_audio_buffer.cleared"
print(f"realtime: {taken} MiB of audio held, the next append refused and the buffer committed whole; a commit that waits "
      f"or runs counts until it is transcribed")
# A commit takes its turn on the model when it is accepted, so an HTTP request that arrives after two commits runs
# after both, as the server runs every request in the order it arrives.
appended(ws, pcms[0] * 4)
ws.send({"type": "input_audio_buffer.commit"})
appended(ws, pcms[1])
ws.send({"type": "input_audio_buffer.commit"})
# The first commit's transcription can begin, and send its deltas, before the second commit is acknowledged.
committed, done = [], []
while len(committed) < 2:
    e = ws.event()
    if e["type"] == "input_audio_buffer.committed":
        committed.append(e)
    elif e["type"].endswith((".completed", ".failed")):
        done.append(e)
first, second = committed
assert transcribe([], [("file", "x.wav", wav24(pcms[1]))])[0] == 200
while len(done) < 2:
    e = ws.event()
    if e["type"].endswith((".completed", ".failed")):
        done.append(e)
assert [(e["type"], e["item_id"]) for e in done] == [("conversation.item.input_audio_transcription.completed", item) for item in
                                                    (first["item_id"], second["item_id"])], done
http = "POST /v1/audio/transcriptions "
heard = f"{len(pcms[1]) / 2 / 24000:.2f} s of audio at 24000 Hz"
for _ in range(50):
    lines = server.logged()
    order = [k for k, line in enumerate(lines)
             if line.startswith((f"realtime {first['item_id']}:", f"realtime {second['item_id']}:")) or line.startswith(http) and heard in line]
    if len(order) >= 3:
        break
    time.sleep(0.1)
ran = ["transcription" if lines[k].startswith(http) else lines[k].split(":")[0] for k in order][-3:]
assert ran == [f"realtime {first['item_id']}", f"realtime {second['item_id']}", "transcription"], ran
print("realtime: two commits and then an HTTP transcription run in that order")


def paced(ws, pcm):
    """Appends 24000 Hz PCM in pieces of 20 ms as fast as it is said."""
    started = time.perf_counter()
    for k, at in enumerate(range(0, len(pcm), 960)):
        time.sleep(max(0.0, started + k * 0.02 - time.perf_counter()))
        ws.send({"type": "input_audio_buffer.append", "audio": base64.b64encode(pcm[at:at + 960]).decode()})


def until_done(ws, count=1):
    """The events up to the count-th completed or failed."""
    events = []
    while sum(e["type"].endswith((".completed", ".failed")) for e in events) < count:
        events.append(ws.event())
    return events


def settle(ws):
    """The events of the audio appended so far: those that come before the answer to an event that is always refused,
    since a commit's goes out as its audio is taken, and then each commit's completed or failed."""
    ws.send({"type": "no.such.event", "event_id": "settle"})
    events = []
    while True:
        e = ws.event()
        if e["type"] == "error" and e["error"]["event_id"] == "settle":
            break
        events.append(e)
    while sum(e["type"] == "input_audio_buffer.committed" for e in events) > sum(e["type"].endswith((".completed", ".failed")) for e in events):
        events.append(ws.event())
    return events


def kinds_of(events, item):
    return [e["type"].rsplit(".", 1)[1] for e in events if e.get("item_id") == item]


# As someone speaks, a buffer appended in real time is read again for deltas, which only add text, before its commit.
longest = max(pcms, key=len)
paced(ws, longest)
ws.send({"type": "input_audio_buffer.commit"})
events = until_done(ws)
item = events[-1]["item_id"]
kinds = kinds_of(events, item)
deltas = [e["delta"] for e in events if e["type"].endswith(".delta")]
assert (late or kinds.index("committed") > 0) and set(kinds[:kinds.index("committed")]) <= {"delta"} and kinds[-1] == "completed" and all(deltas), kinds
# Where the final text goes on from what the deltas gave while it was said, one more delta gives the rest of it; a
# request that streams gives a beginning of it. The text is that of the same samples sent as a file.
deltas_join([e for e in events if e.get("item_id") == item], events[-1]["transcript"])
status, _, body = transcribe([], [("file", "x.wav", wav24(longest))])
assert status == 200 and events[-1]["transcript"] == json.loads(body)["text"], (events[-1], body)
print(f"realtime: {kinds.index('committed')} deltas of {len(longest) / 48000:.1f} s appended in real time before its commit, "
      f"{''.join(deltas)[:30]!r}, then {events[-1]['transcript'][:30]!r}, the text of its samples sent as a file")
# A reading under way when its buffer is committed is stopped, and the commit is recognized whole; a request that streams
# reads nothing.
ws.send({"type": "input_audio_buffer.append", "audio": base64.b64encode(pcms[0] * 6).decode()})
time.sleep(0.05)
ws.send({"type": "input_audio_buffer.commit"})
events = until_done(ws)
assert events[-1]["type"].endswith(".completed") and events[-1]["usage"]["seconds"] == len(pcms[0]) * 6 / 48000, events[-1]
if streams:
    read = [line for line in server.logged() if line.startswith("realtime a reading:")]
    assert not read, read
    print("realtime: a buffer committed while it streamed was recognized whole, and nothing was read again")
else:
    for _ in range(50):
        if any(line.startswith("realtime a reading:") and "stopped: its utterance ended" in line for line in server.logged()):
            break
        time.sleep(0.1)
    else:
        raise SystemExit("no reading stopped when its buffer was committed: " + "".join(list(server.lines)[-5:]))
    print("realtime: a reading under way when its buffer was committed stopped, and the commit was recognized whole")

# server_vad: the dumps joined with silences of 1.5 s, appended in pieces of 20 ms, are cut into the regions of the speech
# speech vad finds in the same samples on the CPU, which the server's detection runs on too, padded as transcription by
# regions pads them; each region is committed and recognized as its samples sent as a WAV file, and their texts join into
# what chunking_strategy gives the whole.
alls = [pcm24(read_npy(os.path.join(d, "audio.npy"))) for d in dumps]
silence = b"\0" * 2 * 36000
joined = b"".join(p + silence for p in alls)
folder = tempfile.mkdtemp()
path = os.path.join(folder, "joined.wav")
with open(path, "wb") as f:
    f.write(wav24(joined))
detection = region_cut.detection_flags(0.5, 300, 500, 10)
speech_found = json.loads(subprocess.run([speech, "vad", vad, "--device", "cpu", "--threads", "1", "--format", "json", *detection, path],
                                         capture_output=True, check=True).stdout)["regions"]
regions = [{"start": s, "end": e} for s, e in region_cut.padded([(r["start"], r["end"]) for r in speech_found], 300, 500, len(joined) / 48000)]
cuts = region_cut.cut_by_longest([(r["start"], r["end"]) for r in speech_found], 500)
shutil.rmtree(folder)
assert len(regions) >= len(alls), regions
vws = server.websocket("/v1/realtime")
assert vws.event()["type"] == "session.created"
vws.send(session({"model": name}, {"type": "server_vad"}))
updated = vws.event()
assert updated["session"]["audio"]["input"]["turn_detection"] == {"type": "server_vad", "threshold": 0.5, "prefix_padding_ms": 300,
                                                                 "silence_duration_ms": 500}, updated
appended(vws, joined, 960)
events = settle(vws)
items = list(dict.fromkeys(e["item_id"] for e in events))
assert len(items) == len(regions), (len(items), regions)


def milliseconds(seconds):
    """Milliseconds rounded half away from zero, as C's llround() rounds them."""
    whole = math.floor(seconds * 1000)
    return whole + (1 if seconds * 1000 - whole >= 0.5 else 0)


parts = []
for k, (item, region, by_longest) in enumerate(zip(items, regions, cuts)):
    mine = [e for e in events if e["item_id"] == item]
    marks = [e for e in mine if not e["type"].endswith(".delta")]
    kinds = [e["type"].rsplit(".", 1)[1] for e in marks]
    assert kinds == ["speech_started", "speech_stopped", "committed", "completed"], kinds
    first, last = round(region["start"] * 24000), round(region["end"] * 24000)
    assert marks[0]["audio_start_ms"] == milliseconds(first / 24000) and marks[1]["audio_end_ms"] == milliseconds(last / 24000), (marks[:2], region)
    done = mine[-1]
    status, _, body = transcribe([("response_format", "verbose_json")], [("file", "x.wav", wav24(joined[2 * first:2 * last]))])
    verbose = json.loads(body)
    assert done["transcript"] == verbose["text"] and done["usage"]["seconds"] == (last - first) / 24000, (done, verbose["text"])
    deltas_join(mine, done["transcript"], by_longest)
    parts.append((first / 24000, {"text": done["transcript"], "stop": done["stop"], **({"languages": [x["code"] for x in done["languages"]]}
                                                                                       if "languages" in done else {})}))
assert [e["previous_item_id"] for e in events if e["type"] == "input_audio_buffer.committed"] == [None] + items[:-1], events
status, _, body = transcribe([("chunking_strategy", "auto")], [("file", "x.wav", wav24(joined))])
assert status == 200 and json.loads(body)["text"] == joined_transcript(parts, False)["text"], (body, parts)
print(f"realtime server_vad: {len(items)} utterances of {len(joined) / 48000:.1f} s appended in pieces of 20 ms, each at the bounds of "
      f"its region and completed with the text of its samples as a file, joined into chunking_strategy's text")
# A region is committed once silence_duration_ms of silence has followed its speech: the first dump's audio up to 580 ms
# after its last speech commits every region of it. The detection takes the 500 ms in its chunks of 32 ms, 512 ms and the
# chunk itself, and its resampler holds back 4.3 ms; Silero VAD's own padding would wait for 600 ms, and 640 ms of audio.
within = [r for r in speech_found if r["end"] < len(alls[0]) / 48000]
ows = server.websocket("/v1/realtime")
assert ows.event()["type"] == "session.created"
ows.send(session({"model": name}, {"type": "server_vad"}))
assert ows.event()["type"] == "session.updated"
appended(ows, joined[:2 * round((within[-1]["end"] + 0.58) * 24000)], 960)
events = settle(ows)
assert sum(e["type"] == "input_audio_buffer.committed" for e in events) == len(within), events
ows.close()
print(f"realtime server_vad: the {len(within)} utterances of the first dump committed with 580 ms of audio after its last speech")
# Appended as fast as it is said, an utterance gets deltas after its speech started and before its commit, and each
# utterance completes with the text of its region sent as a file. A session of its own cuts the audio as speech vad does.
# The audio is the longest of the dumps' (not only the first two): one whose speech lasts longer than the longest region
# of 10 s, as dump.py's 25.5 s clip 2630315561484880103 does, has regions that the longest region cuts, whose deltas a
# stream may carry past the cut.
pws = server.websocket("/v1/realtime")
assert pws.event()["type"] == "session.created"
pws.send(session({"model": name}, {"type": "server_vad"}))
assert pws.event()["type"] == "session.updated"
spoken = max(alls, key=len) + silence
paced(pws, spoken)
events = settle(pws)
pws.close()
folder = tempfile.mkdtemp()
path = os.path.join(folder, "spoken.wav")
with open(path, "wb") as f:
    f.write(wav24(spoken))
found = json.loads(subprocess.run([speech, "vad", vad, "--device", "cpu", "--threads", "1", "--format", "json", *detection, path],
                                  capture_output=True, check=True).stdout)["regions"]
shutil.rmtree(folder)
cut = region_cut.padded([(r["start"], r["end"]) for r in found], 300, 500, len(spoken) / 48000)
by_longest = region_cut.cut_by_longest([(r["start"], r["end"]) for r in found], 500)
items = list(dict.fromkeys(e["item_id"] for e in events))
assert len(items) == len(cut), (items, cut)
kinds = kinds_of(events, items[0])
assert kinds[0] == "speech_started" and (late or "delta" in kinds[:kinds.index("speech_stopped")]) and kinds[-1] == "completed", kinds
for item, (start, end), longest_cut in zip(items, cut, by_longest):
    mine = [e for e in events if e["item_id"] == item]
    status, _, body = transcribe([], [("file", "x.wav", wav24(spoken[2 * round(start * 24000):2 * round(end * 24000)]))])
    assert status == 200 and mine[-1]["transcript"] == json.loads(body)["text"], (mine[-1], body)
    deltas_join(mine, mine[-1]["transcript"], longest_cut)
print(f"realtime server_vad: {kinds[:kinds.index('committed')].count('delta')} deltas of an utterance appended in real time before its commit, "
      f"and {len(items)} utterances, {sum(by_longest)} of them cut by the longest region, completed with the text of their regions sent as a file")
# A commit while speech is under way commits the buffer as the item its speech_started named, without speech_stopped,
# and the detection begins again on the audio that follows; a clear drops the utterance under way. The longest region
# cut at its middle is speech under way that has lasted long enough to be certain.
widest = max(regions, key=lambda r: r["end"] - r["start"])
under_way = joined[2 * round(widest["start"] * 24000):2 * round((widest["start"] + widest["end"]) / 2 * 24000)]
appended(vws, under_way, 960)
vws.send({"type": "input_audio_buffer.commit"})
events = settle(vws)
started = [e for e in events if e["type"] == "input_audio_buffer.speech_started"]
committed = [e for e in events if e["type"] == "input_audio_buffer.committed"]
assert len(started) == len(committed) == 1 and started[0]["item_id"] == committed[0]["item_id"] == events[-1]["item_id"], events
assert not any(e["type"] == "input_audio_buffer.speech_stopped" for e in events) and events[-1]["type"].endswith(".completed"), events
appended(vws, silence, 960)
assert settle(vws) == [], "the detection did not begin again after the commit"
appended(vws, under_way, 960)
vws.send({"type": "input_audio_buffer.clear"})
events = [vws.event()]
while events[-1]["type"] != "input_audio_buffer.cleared":
    events.append(vws.event())
assert [e["type"].rsplit(".", 1)[1] for e in events if not e["type"].endswith(".delta")] == ["speech_started", "cleared"], events
appended(vws, silence, 960)
assert settle(vws) == [], "a cleared utterance went on"
print("realtime server_vad: a commit while speech was under way committed the item speech_started named; a clear dropped it")
# Silence is not held: 30 MiB of it, past the bound of what a session holds, are taken, and a commit after it holds
# only what the detection keeps for a region still to come.
for _ in range(30):
    vws.send({"type": "input_audio_buffer.append", "audio": base64.b64encode(piece).decode()})
assert settle(vws) == [], "silence past the bound was refused or cut into utterances"
vws.send({"type": "input_audio_buffer.commit"})
events = settle(vws)
assert events[-1]["type"].endswith(".completed") and events[-1]["usage"]["seconds"] <= 0.5, events[-1]
vws.close()
print(f"realtime server_vad: 30 MiB of silence taken within the bound, and a commit after it of {events[-1]['usage']['seconds']} s")
# A client that goes away while its commit is transcribed stops the transcription, gives up the turn of the commit
# that waits, and the model serves the next request.
for _ in range(2):
    appended(ws, pcms[0])
    ws.send({"type": "input_audio_buffer.commit"})
    # The first commit's transcription can end, and send its events, before the second commit is taken.
    while (event := ws.event())["type"] != "input_audio_buffer.committed":
        assert event["type"].startswith("conversation.item.input_audio_transcription."), event
ws.sock.close()
status, _, body = transcribe([], [("file", "x.wav", wav24(pcms[0]))])
assert status == 200 and json.loads(body)["text"] == wants[0][0], body
print("realtime: a session that goes on after its errors, and a client gone while its commit was transcribed")
expect_error(server.websocket("/v1/realtime?model=gpt-realtime"), 404, "model_not_found", "model", "/v1/realtime for another model")
expect_error(server.websocket("/v1/realtime?intent=transcription"), 400, "unknown_parameter", "intent", "/v1/realtime with intent")
expect_error(server.websocket("/v1/realtime", {"Origin": "http://elsewhere.test"}), 403, "origin_not_allowed", None,
             "/v1/realtime from another origin")
expect_error(server.websocket("/v1/realtime", {"Host": "elsewhere.test"}), 403, "host_not_allowed", None, "/v1/realtime for another Host")
ws = server.websocket("/v1/realtime", {"Origin": ORIGIN})
assert ws.event()["type"] == "session.created"
ws.close()
print("realtime: /v1/realtime from --cors-origin's origin opens")

out = server.stop()
if out:
    raise SystemExit(f"the server wrote to stdout: {out[:200]!r}")
print("ok")
