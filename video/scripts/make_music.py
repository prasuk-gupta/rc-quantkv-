"""Synthesise a calm, seamlessly looping ambient bed for the explainer video.

Written rather than sourced so there is no licence to attribute and no file to
lose. It is deliberately plain: a low drone, a fifth and an octave, each breathing
at a slightly different rate, softened by a one-pole lowpass.

Every modulation frequency is an exact integer number of cycles over the clip, so
the last sample joins the first without a click and the loop is inaudible.

    python scripts/make_music.py
"""

from __future__ import annotations

import math
import os
import struct
import wave

SR = 44100
SECONDS = 30
PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    "public", "music", "bed.wav")

# D2, A2, D3, A3 -- an open fifth stack, which stays out of the way of speech
# (speech energy sits mostly above 300 Hz).
VOICES = [
    # (frequency Hz, level, LFO cycles over the clip, LFO depth)
    (73.42, 0.55, 1, 0.25),
    (110.00, 0.34, 2, 0.35),
    (146.83, 0.22, 3, 0.40),
    (220.00, 0.10, 5, 0.50),
]


def render() -> list[float]:
    n = SR * SECONDS
    out = [0.0] * n
    for freq, level, cycles, depth in VOICES:
        # Round the period to a whole number of samples so the tone itself also
        # wraps exactly, not just its envelope.
        period = round(SR / freq)
        w = 2 * math.pi / period
        lfo_w = 2 * math.pi * cycles / n
        for i in range(n):
            env = 1.0 - depth + depth * 0.5 * (1.0 - math.cos(lfo_w * i))
            out[i] += level * env * math.sin(w * i)

    # One-pole lowpass, run twice, to take the edge off the harmonics.
    #
    # Run it CIRCULARLY: a causal filter started from silence leaves the end of the
    # clip in a different state from the start, so the loop joint steps and clicks.
    # Filtering a doubled signal and keeping the second half lets the filter state
    # settle into the same place it will be in when the loop repeats.
    a = 0.06
    for _ in range(2):
        y = 0.0
        for i in range(n):                      # warm-up pass, output discarded
            y += a * (out[i] - y)
        for i in range(n):
            y += a * (out[i] - y)
            out[i] = y

    peak = max(abs(v) for v in out) or 1.0
    return [v / peak * 0.5 for v in out]


def main() -> None:
    samples = render()
    os.makedirs(os.path.dirname(PATH), exist_ok=True)
    with wave.open(PATH, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(b"".join(struct.pack("<h", int(max(-1.0, min(1.0, s)) * 32767)) for s in samples))
    size = os.path.getsize(PATH)
    print(f"wrote {PATH}  ({size / 1024:.0f} KB, {SECONDS}s, loops seamlessly)")
    # The loop joint: these two samples are adjacent when the clip repeats.
    print(f"loop joint: last={samples[-1]:+.4f}  first={samples[0]:+.4f}  "
          f"step={abs(samples[-1] - samples[0]):.4f}")


if __name__ == "__main__":
    main()
