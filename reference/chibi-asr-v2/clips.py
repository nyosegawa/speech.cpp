"""Speaks the Japanese clips dump.py runs on with macOS's voice Kyoko, 16 kHz mono in WAVE files of 16 bits.

usage: uv run python clips.py <out dir>

The clips are from 1 to about 40 s long: a word, sentences with numbers and Latin letters, fillers, names a user
dictionary registers, a pause of 3 s, and two paragraphs. They are speech synthesized for the checks, of no person.
"""

import os
import subprocess
import sys

import numpy as np

RATE = 16000
PARAGRAPH = (
    "昔々、ある山のふもとに、小さな村がありました。村の人たちは、毎年秋になると、収穫を祝うお祭りを開いていました。"
    "ある年のこと、夏の間ずっと雨が降らず、田んぼの水がすっかりなくなってしまいました。"
    "村長は、山の奥に住むという龍に、雨を降らせてもらおうと考えました。"
)
CLIPS = {
    "answer": ["はい、そうです。"],
    "greeting": ["おはようございます。今日はとてもいい天気ですね。"],
    "numbers": ["新幹線は十時二十五分に東京駅を出て、AIの展示会が開かれる大阪には、十二時五十二分に着きます。"],
    "fillers": ["えーと、あの、明日の会議は、えー、午後三時からでしたよね。あのー、資料は、えっと、まだできていません。"],
    "names": ["法隆寺を建てた聖徳太子について、逆瀬川さんがシミュラクラの勉強会で発表しました。"],
    # A pause longer than the attention's left context of 2.56 s.
    "pause": ["電気を消してください。", 3.0, "ありがとうございます。それでは、始めましょう。"],
    "paragraph": [PARAGRAPH],
    "story": [
        PARAGRAPH + "そこで、村で一番足の速い若者が選ばれ、龍に会うために旅に出ました。若者は三日三晩歩き続け、ようやく大きな滝の前に"
        "たどり着きました。若者が村の様子を正直に話すと、龍は空に昇り、恵みの雨を降らせてくれたということです。"
    ],
}


def spoken(text, path):
    """`text` in Kyoko's voice as float32 samples, through the WAVE file `path`."""
    subprocess.run(["say", "-v", "Kyoko", "-o", path, "--file-format=WAVE", f"--data-format=LEI16@{RATE}", text], check=True)
    import soundfile

    samples, rate = soundfile.read(path, dtype="float32")
    assert rate == RATE and samples.ndim == 1, path
    return samples


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    import soundfile

    os.makedirs(sys.argv[1], exist_ok=True)
    for name, parts in CLIPS.items():
        path = os.path.join(sys.argv[1], name + ".wav")
        samples = np.concatenate([spoken(p, path) if isinstance(p, str) else np.zeros(int(p * RATE), np.float32) for p in parts])
        soundfile.write(path, samples, RATE, subtype="PCM_16")
        print(f"{path}: {len(samples) / RATE:.2f} s")
