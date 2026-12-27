"""Dump forced and sampled rows, delayed audio frames and transcript events.
Usage: uv run text.py CHECKOUT ARTIFACT OUTPUT also writes these files.
"""

import random

import torch


def dump(folder, tok, step):
    from zonos3 import program as p

    def ids(values):
        return ",".join(map(str, values)) or "-"

    with (folder / "masks.txt").open("w") as f:
        for name in ("PLAIN", "TRANSCRIPT", "STREAM"):
            print("".join(str(int(v)) for v in p.text_mask(name).tolist()), file=f)

    rng = random.Random(411)
    with (folder / "spans.txt").open("w") as f:
        for prefix in (0, 3, 17):
            for limit, count, stops in [(1, 1, []), (31, 31, []), (31, 4, [0, 1, 3]), (60, 27, [9]), (14, 14, [2])]:
                before = torch.tensor([[rng.randrange(4096) for _ in range(10)] for _ in range(prefix)])
                span = p.AudioSpan(limit, before)
                print("begin", limit, ids(before.flatten().tolist()), file=f)
                while not span.complete:
                    force, allow = span.controls()
                    row = [int(x) if x >= 0 else rng.randrange(4096) for x in force]
                    if span.j == prefix + count:
                        for c in stops:
                            assert allow[c]
                            row[c] = p.EOA
                    if span.j == prefix + 2:
                        row[0] = p.AUDIO_PAD
                    frame = span.push(row)
                    print("row", ids(force.tolist()), ids(allow.int().tolist()), ids(row),
                          "-" if frame is None else ids(frame.flatten().tolist()), int(span.complete),
                          int(span.length_stop), file=f)

    with (folder / "live.txt").open("w") as f:
        words = tok.chat_text_ids("日本語の発話です。")
        emoji = tok.chat_text_ids("🦤")
        for chunks in [[], [(1, True, words + [p.END])], [(5, False, words + [p.MORE]), (17, True, words + [p.END])],
                       [(8, False, emoji[:1] + [p.END]), (8, False, emoji[1:] + [p.MORE])],
                       [(1, False, [words[0]] * 65), (2, True, [words[1]] * 66)], [(8, True, emoji[:1] + [p.END])]]:
            stream = p.StreamedASR(tok, step)
            print("begin", file=f)

            def event(action, value, events=()):
                state = stream.mode.value
                if any(isinstance(e, p.Finished) and e.reason == "length" for e in events):
                    state = "limit"
                delta = "".join(e.text for e in events if isinstance(e, p.TextDelta))
                # Waiting leaves a budget-exhausting token for the next chunk rather than feeding it now.
                rows = []
                if stream.mode == p.Mode.TEXT:
                    rows = [int((r[0] if isinstance(r, tuple) else r)[-1]) for r in stream.pending]
                    stream.pending.clear()
                print(action, value, state, ids(rows), delta.encode().hex() or "-", file=f)

            for frames, final, seq in chunks:
                stream.feed(torch.zeros(frames, 1024), final)
                event("final" if final else "feed", frames)
                for token in seq:
                    event("token", token, stream.on_text(token))
            if stream.mode == p.Mode.WAIT:
                stream.end()
                event("end", 0)
                if stream.mode == p.Mode.TEXT:
                    event("token", p.END, stream.on_text(p.END))
