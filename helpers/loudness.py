"""How loud a pure tone sounds: ISO 226 equal-loudness contours, and sones.

The ear is far less sensitive at low frequencies: at 60 phon (as loud as a 60 dB tone at
1 kHz), an 82 Hz tone needs about 82 dB. ISO 226 gives these contours from listening
measurements down to 20 Hz, so they rest on data even where the roughness curve in
hearing.py doesn't.

The table and formula are ISO 226:2003 (section 4.1), as transcribed in two independent
public implementations that agree value for value: a MATLAB iso226 function
(dsprelated.com/showcode/174.php) and a Python one
(crackedbassoon.com/writing/equal-loudness-contours). The 2023 edition differs by at
most 0.6 dB. The formula is valid from 0 to 90 phon, and from 20 Hz to 12.5 kHz;
between the table's frequencies its parameters are interpolated on a log-frequency axis.

Loudness in sones doubles every 10 phon above 40 phon (1 sone = 40 phon); that rule is
used at every level here, though real loudness falls off faster below about 40 phon, so
very quiet harmonics are counted as somewhat louder than they are.

    >>> round(spl_at_phon(60, 1000), 1), round(spl_at_phon(60, 82.4), 1)
    (60.0, 81.6)
    >>> round(phon_at_spl(81.6, 82.4), 1)
    60.0
    >>> phon_at_spl(10, 82.4) is None                    # below hearing threshold
    True
"""
import math
from functools import lru_cache

# ISO 226:2003, Table 1: frequency (Hz), exponent for loudness perception (alpha_f),
# magnitude of the linear transfer function normalised at 1 kHz (L_U, dB), and threshold
# of hearing (T_f, dB SPL).
FREQS = [20, 25, 31.5, 40, 50, 63, 80, 100, 125, 160, 200, 250, 315, 400, 500, 630, 800,
         1000, 1250, 1600, 2000, 2500, 3150, 4000, 5000, 6300, 8000, 10000, 12500]
ALPHA_F = [0.532, 0.506, 0.480, 0.455, 0.432, 0.409, 0.387, 0.367, 0.349, 0.330, 0.315,
           0.301, 0.288, 0.276, 0.267, 0.259, 0.253, 0.250, 0.246, 0.244, 0.243, 0.243,
           0.243, 0.242, 0.242, 0.245, 0.254, 0.271, 0.301]
L_U = [-31.6, -27.2, -23.0, -19.1, -15.9, -13.0, -10.3, -8.1, -6.2, -4.5, -3.1, -2.0,
       -1.1, -0.4, 0.0, 0.3, 0.5, 0.0, -2.7, -4.1, -1.0, 1.7, 2.5, 1.2, -2.1, -7.1, -11.2,
       -10.7, -3.1]
T_F = [78.5, 68.7, 59.5, 51.1, 44.0, 37.5, 31.5, 26.5, 22.1, 17.9, 14.4, 11.4, 8.6, 6.2,
       4.4, 3.0, 2.2, 2.4, 3.5, 1.7, -1.3, -4.2, -6.0, -5.4, -1.5, 6.0, 12.6, 13.9, 12.3]

PHON_MIN, PHON_MAX = 0.0, 90.0          # the formula's valid range
DEFAULT_LEVEL = 70                      # dB SPL of a note's fundamental, when not given


def _params(hz):
    """alpha_f, L_U and T_f at hz, interpolated on a log-frequency axis (clamped to the
    table's 20 Hz to 12.5 kHz)."""
    x = math.log(min(max(hz, FREQS[0]), FREQS[-1]))
    logs = [math.log(f) for f in FREQS]
    k = max(i for i in range(len(logs) - 1) if logs[i] <= x) if x < logs[-1] else len(logs) - 2
    w = (x - logs[k]) / (logs[k + 1] - logs[k])
    return tuple(table[k] + w * (table[k + 1] - table[k]) for table in (ALPHA_F, L_U, T_F))


def spl_at_phon(phon, hz):
    """The sound pressure level (dB SPL) a pure tone at hz needs to sound as loud as
    `phon` (ISO 226:2003, 4.1)."""
    af, lu, tf = _params(hz)
    a_f = (4.47e-3 * (10 ** (0.025 * phon) - 1.15)
           + (0.4 * 10 ** ((tf + lu) / 10 - 9)) ** af)
    return 10 / af * math.log10(a_f) - lu + 94


def phon_at_spl(spl, hz):
    """How loud (phon) a pure tone at hz and `spl` dB SPL sounds, by inverting
    spl_at_phon. None below the 0-phon contour (inaudible); capped at 90 phon, the top
    of the formula's range."""
    if spl <= spl_at_phon(PHON_MIN, hz):
        return None
    if spl >= spl_at_phon(PHON_MAX, hz):
        return PHON_MAX
    lo, hi = PHON_MIN, PHON_MAX
    for _ in range(50):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if spl_at_phon(mid, hz) < spl else (lo, mid)
    return lo


def sones(phon):
    """Loudness in sones: 1 at 40 phon, doubling every 10 phon. 0 when inaudible."""
    return 0.0 if phon is None else 2 ** ((phon - 40) / 10)


@lru_cache(maxsize=65536)
def relative_loudness(amplitude, hz, level=DEFAULT_LEVEL):
    """How loud a partial sounds, relative to a 1 kHz tone at `level` dB SPL: the partial
    is at `level` dB plus its amplitude (1 = the fundamental's), at hz.

    >>> round(relative_loudness(1, 1000), 2), round(relative_loudness(0.5, 1000), 2)
    (1.0, 0.66)
    >>> round(relative_loudness(1, 82.4), 2)    # a low E fundamental at 70 dB: about 43 phon
    0.15
    """
    return sones(phon_at_spl(level + 20 * math.log10(amplitude), hz)) / sones(level)
