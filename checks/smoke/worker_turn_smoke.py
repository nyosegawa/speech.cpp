"""Exercise turn-taking streams, comparing interleaved chunks to separate WAVE files read by speech vap.

Usage: python3 checks/smoke/worker_turn_smoke.py SPEECH MODEL [--device DEVICE] [--threads N]
"""

import argparse
import base64
import json
from pathlib import Path
import random
import struct
import subprocess
import tempfile
import wave

from worker_client import Worker, short


def recording(speech, model, options, samples):
    """Read the very same signed samples through the CLI, with the speakers in separate files."""
    with tempfile.TemporaryDirectory() as folder:
        paths = []
        for n, channel in enumerate(zip(*samples)):
            path = str(Path(folder) / f"{n}.wav")
            with wave.open(path, "wb") as f:
                f.setparams((1, 2, 16000, 0, "NONE", ""))
                f.writeframes(struct.pack(f"<{len(samples)}h", *channel))
            paths.append(path)
        out = subprocess.check_output([speech, "vap", model, *paths, *options])
    return [json.loads(line) for line in out.splitlines()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("speech")
    parser.add_argument("model")
    parser.add_argument("--device")
    parser.add_argument("--threads")
    args = parser.parse_args()
    options = []
    if args.device:
        options.extend(["--device", args.device])
    if args.threads:
        options.extend(["--threads", args.threads])
    frame = 1280
    rng = random.Random(13)
    samples = [(rng.randrange(-16000, 16000) if i < 2 * frame else 0,
                rng.randrange(-4000, 4000) if i > frame else 0) for i in range(4 * frame + 87)]
    pcm = b"".join(struct.pack("<hh", *pair) for pair in samples)
    expected = recording(args.speech, args.model, options, samples)
    if len(expected) != len(samples) // frame:
        raise SystemExit(f"speech vap predicted {len(expected)} frames from {len(samples)} samples")
    w = Worker(args.speech, args.model, options)
    w.check_model_information()

    def start(key, rate=16000):
        w.request({"type": "turn_taking", "id": key, "sample_rate": rate})

    def chunk(key, seq, data):
        w.send({"type": "chunk", "id": key, "seq": seq, "pcm": base64.b64encode(data).decode()})

    def finish(key):
        w.send({"type": "hang_up", "id": key})

    def check(messages, key):
        if len(messages) != len(expected) + 1:
            raise SystemExit(f"unexpected number of answers to {key}: {len(messages)}")
        for i, (msg, frame) in enumerate(zip(messages, expected)):
            if (msg.get("id"), msg["type"], msg.get("seq"), msg.get("frame")) != (key, "prediction", i, frame):
                raise SystemExit(f"prediction {i} differs from the two WAVE files: {short(msg)}")
        last = messages[-1]
        if (last.get("id"), last["type"], last.get("frames")) != (key, "end", len(expected)):
            raise SystemExit(f"unexpected last answer: {short(last)}")

    start("live")
    chunk("live", 0, pcm[:444])
    chunk("live", 1, pcm[444:4 * frame])
    first = w.next_for("live")
    if first["type"] != "prediction":
        raise SystemExit(f"no prediction at the first complete frame: {short(first)}")
    start("queued")
    chunk("queued", 0, pcm)
    finish("queued")
    for seq, pos in enumerate(range(frame * 4, len(pcm), 4 * 333), 2):
        chunk("live", seq, pcm[pos:pos + 4 * 333])
    finish("live")
    live = [first] + w.until("live")
    check(live, "live")
    queued = w.until("queued")
    check(queued, "queued")
    if queued[0]["_at"] < live[-1]["_at"]:
        raise SystemExit("the queued stream predicted before the live stream ended")

    start("partial")
    chunk("partial", 0, pcm[:4 * (frame - 1)])
    finish("partial")
    partial = w.until("partial")
    if len(partial) != 1 or partial[0]["type"] != "end" or partial[0].get("frames") != 0:
        raise SystemExit(f"the worker emitted a prediction before a whole frame arrived: {short(partial[0])}")

    start("wrong-rate", 8000)
    w.terminal("wrong-rate", "error", "invalid_argument", "sample_rate")
    w.request({"type": "dialogue", "id": "wrong-task", "sample_rate": 16000})
    w.terminal("wrong-task", "error", "unsupported", "type")

    start("cancel")
    chunk("cancel", 0, pcm[:frame * 4])
    if w.next_for("cancel")["type"] != "prediction":
        raise SystemExit("the stream to cancel did not start")
    start("broken")
    chunk("broken", 0, pcm[:2])
    w.terminal("broken", "error", "invalid_argument", "pcm")
    chunk("broken", 1, pcm)
    finish("broken")
    w.send({"type": "cancel", "id": "cancel"})
    w.terminal("cancel", "cancelled")
    chunk("cancel", 1, pcm)
    finish("cancel")

    start("broken")
    chunk("broken", 0, pcm[:frame * 4])
    if w.next_for("broken")["type"] != "prediction":
        raise SystemExit("the worker could not reuse the id of a failed stream")
    chunk("broken", 2, pcm)
    w.terminal("broken", "error", "invalid_argument", "seq")
    finish("broken")
    start("eof")
    chunk("eof", 0, pcm)
    check(w.close(), "eof")
    print("ok")


if __name__ == "__main__":
    main()
