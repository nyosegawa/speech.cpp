"""Mixes a recording of one speaker with another speaker's, for dumps of focus mode (dump.py --speaker): the second
scaled to `sir` dB below the first by their RMS, cut or padded with zeros to the first's length, the sum brought down to
a peak of 0.99 where it is above, written as mono float32 at the first's rate.

usage: uv run --project haas python mix.py <target.wav> <other.wav> <sir dB> <out.wav>
"""

import sys

import numpy as np
import soundfile

if len(sys.argv) != 5:
    raise SystemExit(__doc__)
target, rate = soundfile.read(sys.argv[1], dtype="float32")
other, other_rate = soundfile.read(sys.argv[2], dtype="float32")
assert rate == other_rate and target.ndim == other.ndim == 1, "give two mono recordings at one rate"
other = np.pad(other, (0, max(0, len(target) - len(other))))[: len(target)]
gain = np.sqrt(np.mean(target.astype(np.float64) ** 2) / np.mean(other.astype(np.float64) ** 2)) * 10 ** (-float(sys.argv[3]) / 20)
mixed = (target + gain * other).astype(np.float32)
mixed /= max(1.0, float(np.abs(mixed).max()) / 0.99)
soundfile.write(sys.argv[4], mixed, rate, subtype="FLOAT")
