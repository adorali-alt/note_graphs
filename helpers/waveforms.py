"""How two or more notes' waveforms line up: repeats, near misses, flips, the wave-sum
envelope, and how far equal temperament drifts. Pure calculation; plot_repeat draws it.

Notes are given as frequency ratios above a base note (the first ratio is 1). Time is
measured in cycles of the base note, and every note starts at phase 0.

    >>> from fractions import Fraction
    >>> sixth = pattern([Fraction(1), Fraction(5, 3)], [1.0, 2 ** (9 / 12)],
    ...                 name="M6", text="5/3", tolerance=0.05, window=8)
    >>> sixth.q, sixth.counts, sixth.flips
    (3, [3, 5], [1.5, 4.5, 7.5])
"""
import cmath
import math
from dataclasses import dataclass, field

from helpers.hearing import roughness

STEP = 0.001                 # time resolution of the near-miss search, in base cycles


def phase_error(t, ratios):
    """How far (in cycles) all the waves are from being back at their starting phase at
    time t: each note is off by its distance to a whole cycle, combined as a hypotenuse.

    >>> round(phase_error(2, [1, 1.5]), 3), round(phase_error(1, [1, 1.5]), 3)
    (0.0, 0.5)
    """
    return math.hypot(*(r * t - round(r * t) for r in ratios))


def flipped_error(t, ratios):
    """Like phase_error, but measured from half a cycle past the start for every wave,
    where each wave (and so their sum) is upside down."""
    return math.hypot(*(r * t - 0.5 - round(r * t - 0.5) for r in ratios))


def near_misses(ratios, q, tolerance, window, error=phase_error):
    """[(time, error)] for local minima of error() below the tolerance, before the
    first exact repeat at time q and within the window. Errors mirror around q/2
    (error(q-t) == error(t)), so only the first half is searched; the mirror images add
    nothing new. Exact hits (error 0, i.e. an exact flipped repeat at q/2) are left out:
    exact_flips reports those."""
    n = int(min(window, q / 2) / STEP)
    errs = [error(i * STEP, ratios) for i in range(n + 2)]
    return [(i * STEP, errs[i]) for i in range(1, n + 1)
            if errs[i] < errs[i - 1] and errs[i] <= errs[i + 1]
            and 1e-9 < errs[i] < tolerance]


def exact_flips(counts, q, window):
    """Times within the window when the sum is exactly the pattern upside down. Every
    note's cycle count at q/2 (count/2) must be a half-integer, so every count must be
    odd; it then recurs every q cycles.

    >>> exact_flips([3, 5], 3, 8), exact_flips([2, 3], 2, 8)
    ([1.5, 4.5, 7.5], [])
    """
    if any(c % 2 == 0 for c in counts) or q / 2 > window:
        return []
    return [q / 2 + k * q for k in range(int((window - q / 2) // q) + 1)]


def envelope(ratios, t):
    """The wave-sum envelope at time t: the outline the summed wave (each note at height
    1/len(ratios)) swells and fades inside, |mean of e^(2 pi i r t)|. For two notes it
    is |cos(pi (r - 1) t)|.

    >>> round(envelope([1, 2], 0.5), 6), round(envelope([1, 2], 1), 6)
    (0.0, 1.0)
    """
    return abs(sum(cmath.exp(2j * math.pi * r * t) for r in ratios)) / len(ratios)


def swell_roughness(ratios, base_hz):
    """How rough the roughest neighbouring pair of notes is as pure tones, 0 to 1: how
    strongly the envelope's swell is heard. Two notes that share an auditory filter make
    its output swell; notes a band or more apart each have their own channel, so the
    envelope is then just geometry, not something you hear.

    >>> round(swell_roughness([1, 9 / 8], 220), 2), round(swell_roughness([1, 2], 220), 2)
    (0.97, 0.0)
    """
    freqs = [base_hz * r for r in ratios]
    return max(roughness(a, b) for a, b in zip(freqs, freqs[1:]))


# A common fundamental below this, or one the base note is above this harmonic of, is
# not heard as a pitch (two-tone residue pitch needs low harmonic numbers: Houtsma and
# Goldstein 1972).
FUNDAMENTAL_MIN_HZ = 30
FUNDAMENTAL_MAX_HARMONIC = 6


def fundamental_heard(base_hz, q):
    """Whether the common fundamental base_hz / q (the note the base is the q-th
    harmonic of) can be heard as a pitch.

    >>> fundamental_heard(220, 2), fundamental_heard(220, 15), fundamental_heard(110, 5)
    (True, False, False)
    """
    return base_hz / q >= FUNDAMENTAL_MIN_HZ and q <= FUNDAMENTAL_MAX_HARMONIC


@dataclass
class Pattern:
    """Everything the repeat chart shows for one interval or chord."""
    name: str
    text: str                    # e.g. "3/2" or "4:5:6"
    ratios: list                 # float ratios above the base note
    q: int                       # base cycles in one repeating pattern
    counts: list                 # each note's cycles in one pattern
    cents_off: float             # worst note's equal-temperament error, in cents
    slip_deg: float              # worst note's equal-temperament slip per repeat
    beat_cycles: float = None    # slowest equal-temperament beat, in base cycles
    beat_faint: bool = False     # ...between harmonics too faint to matter
    pair_hz: list = field(default_factory=list)   # every loud-enough pair's beat, Hz
    near: list = field(default_factory=list)      # [(time, error)] near misses
    flip_near: list = field(default_factory=list)  # [(time, error)] flipped near misses
    flips: list = field(default_factory=list)     # exact flip times


def pattern(justs, equals, *, name, text, tolerance, window, flipped=True,
            base_hz=220.0, faint_above=6):
    """The Pattern for notes at just ratios `justs` (Fractions, first = 1) above the
    base, whose equal-tempered ratios are `equals`."""
    q = math.lcm(*(j.denominator for j in justs))     # base cycles in one pattern
    counts = [int(j * q) for j in justs]               # each note's cycles in it
    ratios = [float(j) for j in justs]
    # Equal-temperament beats between every two notes. Notes at exact ratio a/b (lowest
    # terms) lock the lower note's a-th harmonic onto the upper note's b-th; in equal
    # temperament those drift apart at base_hz * |b*e_hi - a*e_lo| beats a second.
    beats = []                   # (too faint?, beats per base cycle)
    for lo in range(len(justs)):
        for hi in range(lo + 1, len(justs)):
            rel = justs[hi] / justs[lo]
            a, b = rel.numerator, rel.denominator
            rate = abs(b * equals[hi] - a * equals[lo])
            if rate > 1e-9:
                beats.append((a > faint_above, rate))
    slowest = min(beats) if beats else None            # loud-enough pairs first
    return Pattern(
        name=name, text=text, ratios=ratios, q=q, counts=counts,
        cents_off=max(abs(1200 * math.log2(e / r)) for e, r in zip(equals, ratios)),
        # Equal temperament never repeats exactly: after q base cycles each note has
        # done e*q cycles instead of its whole count, so it has slipped by the difference.
        slip_deg=max(abs(e * q - c) for e, c in zip(equals, counts)) * 360,
        beat_cycles=1 / slowest[1] if slowest else None,
        beat_faint=bool(slowest and slowest[0]),
        pair_hz=sorted(base_hz * rate for faint, rate in beats if not faint),
        near=near_misses(ratios, q, tolerance, window),
        flip_near=near_misses(ratios, q, tolerance, window, flipped_error) if flipped else [],
        flips=exact_flips(counts, q, window) if flipped else [],
    )
