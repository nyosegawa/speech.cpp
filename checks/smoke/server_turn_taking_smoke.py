"""Check the turn-taking HTTP endpoint against speech vap on two aligned speaker tracks.

usage: python3 checks/smoke/server_turn_taking_smoke.py SPEECH MODEL STEREO.wav [-- --device cpu]
The input has two channels of 16-bit PCM at 16 kHz, as in MaAI's example/wav_sample/jpn_mix_16k.wav.
"""

import io
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import wave

from server_client import Server, expect_error


def wav(pcm, rate=16000, channels=1):
    body = io.BytesIO()
    with wave.open(body, "wb") as f:
        f.setparams((channels, 2, rate, 0, "NONE", "not compressed"))
        f.writeframes(pcm)
    return body.getvalue()


def check_frame(frame, step):
    assert math.isclose(frame["time_sec"], step * 0.08), frame
    for key in ("p_now", "p_future", "vad", "p_bins_now", "p_bins_future"):
        assert len(frame[key]) == 2 and all(0 <= v <= 1 for v in frame[key]), frame
    assert len(frame["p_bins"]) == 2
    for i, bins in enumerate(frame["p_bins"]):
        assert len(bins) == 4 and all(0 <= v <= 1 for v in bins), frame
        assert math.isclose(frame["p_bins_now"][i], sum(bins[:2]) / 2, abs_tol=1e-6)
        assert math.isclose(frame["p_bins_future"][i], sum(bins[2:]) / 2, abs_tol=1e-6)


args = sys.argv[1:]
options = args[args.index("--") + 1:] if "--" in args else []
args = args[:args.index("--")] if "--" in args else args
if len(args) != 3:
    raise SystemExit("usage:" + __doc__.split("usage:")[1].rstrip())
speech, model, path = args
with wave.open(path) as source:
    assert source.getparams()[:3] == (2, 2, 16000)
    stereo = source.readframes(1280 * 8 + 1279)
    assert len(stereo) == (1280 * 8 + 1279) * 4
a, b = (b"".join(pair[i] for pair in struct.iter_unpack("<2s2s", stereo)) for i in (0, 1))
with tempfile.TemporaryDirectory() as work:
    first, second = Path(work) / "a.wav", Path(work) / "b.wav"
    first.write_bytes(wav(a))
    second.write_bytes(wav(b))
    command = [speech, "vap", model, first, second, *options]
    result = subprocess.run(command, capture_output=True, check=True)
    frames = [json.loads(line) for line in result.stdout.splitlines()]
    assert len(frames) == 8, len(frames)
    for step, frame in enumerate(frames, 1):
        check_frame(frame, step)
    for invalid in (wav(b[:-2]), wav(b, rate=8000), wav(stereo, channels=2)):
        second.write_bytes(invalid)
        refused = subprocess.run(command, capture_output=True)
        assert refused.returncode and not refused.stdout, refused

server = Server(speech, [model, *options])
model_id = json.loads(server.call("GET", "/v1/models")[2])["data"][0]["id"]
endpoint = "/v1/audio/turn_taking"
files = [("file_a", "a.wav", wav(a)), ("file_b", "b.wav", wav(b))]
for fields, parts in [([], files), ([("model", model_id)], files[::-1])]:
    status, _, body = server.post_form(endpoint, fields, parts)
    assert status == 200 and json.loads(body)["frames"] == frames, body[:500]

for fields, parts, status, code, param in [
    ([], files[:1], 400, "missing_required_parameter", "file_b"),
    ([], files + files[:1], 400, "invalid_value", "file_a"),
    ([("model", "no-such-model")], files, 404, "model_not_found", "model"),
    ([("unexpected", "1")], files, 400, "unknown_parameter", "unexpected"),
    ([("file_b", "b.wav")], files[:1], 400, "invalid_type", "file_b"),
    ([], files[:1] + [("file_b", "b.wav", b"not a WAVE")], 400, "unsupported_value", "file_b"),
    ([], files[:1] + [("file_b", "b.wav", wav(b[:-2]))], 400, "invalid_value", "file_b"),
    ([], [("file_a", "a.wav", wav(a, rate=8000)), files[1]], 400, "invalid_value", "file_a"),
    ([], [("file_a", "a.wav", wav(stereo, channels=2)), files[1]], 400, "invalid_value", "file_a"),
]:
    expect_error(server.post_form(endpoint, fields, parts), status, code, param, param)
server.stop()
print("ok")
