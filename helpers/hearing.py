"""A simple model of how the ear hears two tones: auditory filters and roughness.

The inner ear works like a bank of overlapping channels (auditory filters), each
listening to a band of frequencies. A channel can't tell apart two tones that both fall
in its band: it carries their sum, one tone whose loudness swells and fades at the
difference of their frequencies. What you hear depends on how fast that swell is and how
far apart the two tones are compared with the width of the ear's filters.

Filter width is the equivalent rectangular bandwidth (ERB) of Glasberg and Moore (1990):
about 31 Hz at 55 Hz, 48 Hz at 220 Hz, 133 Hz at 1 kHz. Separations are measured in
ERBs ("bands" below means auditory filter widths, in ERBs).

How rough two pure tones sound is Sethares' (1993) fit to Plomp and Levelt's (1965)
listening data, written directly in Hz: roughness rises from zero for identical tones,
peaks, and fades, and the peak sits at a faster beat rate for higher tones (about 18 Hz
apart at 55 Hz, 22 Hz at 220 Hz, 36 Hz at 1 kHz). The curve doesn't depend on any
filter-width formula, so filter width (ERB) only decides how separations are displayed.

    >>> round(erb(220))
    48
    >>> round(roughest_hz(220)), round(roughest_hz(1000))
    (22, 36)
    >>> zone_of(440, 440 * 16 / 15).name                       # minor second at A4
    'rough'
    >>> zone_of(220, 220 * 16 / 15).name        # at A3: 14.7 beats a second, just slow
    'slow beats'
    >>> zone_of(880, 1320).name                                # fifth at A5
    'separate bands'

Limitations:
  * By default loudness is ignored: every frequency counts equally, although the ear is
    much less sensitive at low frequencies, which overstates low-register roughness.
    Harmonic n is assumed to have strength 1/n. Pass `level` (dB SPL of each note's
    fundamental) to total_roughness or chord_roughness to weight each harmonic by how
    loud it sounds instead, from the ISO 226 equal-loudness contours (loudness.py).
  * The curve describes pairs of pure tones. Other sounds peak elsewhere: for a tone
    whose loudness is wobbled (amplitude-modulated), roughness peaks near 70 wobbles a
    second at 1 kHz.
  * Plomp and Levelt measured down to about 125 Hz; below that (the bottom octave and a
    half of the piano) the curve is extrapolated, so A1 and A2 results are the least
    certain. Sethares' fit simply continues downwards. Pass `low` to choose another way
    to continue it: "erb" or "critical band" keep the fit down to MEASURED_FROM_HZ and
    below it shrink the roughest spacing in step with that measure of filter width
    (Glasberg and Moore's ERB, or Zwicker and Terhardt's critical band). LOW_MODELS
    lists all three; the spread between them is a range for the unmeasured part. It
    turns out small, because every filter-width measure levels off at low pitches:

    >>> [round(roughest_hz(82.4, low=m), 1) for m in LOW_MODELS]
    [19.0, 17.4, 19.7]

  * Plomp and Levelt reported their measurements relative to the critical-band widths
    of their day; Sethares' refit turns them into Hz with its own frequency scaling,
    which is what is used here.
"""
import math
from dataclasses import dataclass

__all__ = ["ROUGHNESS_UNIT", "COINCIDENT_HZ", "SLOW_BEAT_MAX_HZ", "Zone", "HarmonicPair",
           "erb", "band_separation", "hz_for_bands", "roughness", "roughest_hz", "zones_at",
           "zone_of", "fluctuates_in_one_band", "harmonic_pairs", "nearest_pairs",
           "total_roughness", "chord_roughness", "critical_bandwidth", "LOW_MODELS",
           "MEASURED_FROM_HZ"]

# Not a physical unit (that would be the asper): a relative score, comparable across charts.
ROUGHNESS_UNIT = "1 = two equally loud pure tones at the roughest spacing"

COINCIDENT_HZ = 1e-6

# Plomp and Levelt's measurements went down to about this pitch; below it, roughness is
# extrapolated, in one of these ways (see roughest_hz).
MEASURED_FROM_HZ = 125
LOW_MODELS = ("sethares", "erb", "critical band")

# Below about 15 swells a second the ear follows each one (beats you can count); above
# it, they blur into roughness (Zwicker and Fastl).
SLOW_BEAT_MAX_HZ = 15


_ERB_A, _ERB_B = 24.7, 24.7 * 4.37 / 1000


def erb(hz):
    """Equivalent rectangular bandwidth of the auditory filter centred at hz, in Hz
    (Glasberg and Moore, 1990)."""
    return _ERB_A + _ERB_B * hz


def critical_bandwidth(hz):
    """Critical bandwidth at hz, in Hz (Zwicker and Terhardt, 1980): about 100 Hz wide
    below 500 Hz, widening above. Used only to extrapolate roughness below
    MEASURED_FROM_HZ (low="critical band").

    >>> round(critical_bandwidth(100)), round(critical_bandwidth(1000))
    (101, 162)
    """
    return 25 + 75 * (1 + 1.4 * (hz / 1000) ** 2) ** 0.69


def band_separation(f1, f2):
    """How many auditory filter widths (ERBs) apart two frequencies are, using the
    filter at their average pitch."""
    return abs(f2 - f1) / erb((f1 + f2) / 2)


def hz_for_bands(f_low, bands):
    """The Hz difference that puts a tone `bands` ERBs above a tone at f_low (the
    inverse of band_separation). Infinite stays infinite.

    >>> round(band_separation(220, 220 + hz_for_bands(220, 1.5)), 6)
    1.5
    """
    if bands == math.inf:
        return math.inf
    return bands * (_ERB_A + _ERB_B * f_low) / (1 - bands * _ERB_B / 2)


_B1, _B2 = 3.51, 5.75        # how fast roughness rises and fades
_D_STAR, _S1, _S2 = 0.24, 0.0207, 18.96   # how the curve stretches with pitch
_Y_PEAK = math.log(_B2 / _B1) / (_B2 - _B1)
_PEAK = math.exp(-_B1 * _Y_PEAK) - math.exp(-_B2 * _Y_PEAK)


def _scale(f_low):
    """Sethares' stretch factor for a pair whose lower tone is at f_low: the curve is
    wider (in Hz) for higher tones."""
    return _D_STAR / (_S1 * f_low + _S2)


def roughness(f1, f2, low="sethares"):
    """How rough two equally loud pure tones at f1 and f2 Hz sound, 0 to 1: 0 when they
    coincide, 1 at the roughest spacing for that pitch, fading towards 0 once they are
    well apart. `low` picks how the curve is extrapolated below MEASURED_FROM_HZ (see
    roughest_hz); above it, every choice gives the same answer.

    >>> round(roughness(220, 220), 2), round(roughness(220, 220 + roughest_hz(220)), 2)
    (0.0, 1.0)
    >>> round(roughness(82.4, 100, low="erb"), 3) != round(roughness(82.4, 100), 3)
    True
    """
    y = _Y_PEAK * abs(f2 - f1) / roughest_hz(min(f1, f2), low)
    return (math.exp(-_B1 * y) - math.exp(-_B2 * y)) / _PEAK


def roughest_hz(f_low, low="sethares"):
    """How far apart, in Hz, two pure tones are when roughest, for a lower tone at
    f_low. Below MEASURED_FROM_HZ, `low` says how to extrapolate: "sethares" continues
    his fit; "erb" and "critical band" scale the value at MEASURED_FROM_HZ by how much
    narrower that filter-width measure is at f_low."""
    sethares = _Y_PEAK / _scale(f_low)
    if low == "sethares" or f_low >= MEASURED_FROM_HZ:
        return sethares
    width = {"erb": erb, "critical band": critical_bandwidth}[low]
    return _Y_PEAK / _scale(MEASURED_FROM_HZ) * width(f_low) / width(MEASURED_FROM_HZ)


def _falls_to_hz(f_low, level):
    """The Hz difference beyond the peak where roughness has fallen to `level`."""
    lo, hi = _Y_PEAK, 20.0
    for _ in range(60):
        mid = (lo + hi) / 2
        value = (math.exp(-_B1 * mid) - math.exp(-_B2 * mid)) / _PEAK
        lo, hi = (mid, hi) if value > level else (lo, mid)
    return lo / _scale(f_low)


@dataclass(frozen=True)
class Zone:
    """A range of separations that all sound the same way, for one pitch."""
    name: str
    hz_low: float            # inclusive, Hz apart
    hz_high: float           # exclusive, Hz apart
    low: float               # the same edges in ERBs, for drawing
    high: float
    channels: str
    heard_as: str
    fluctuates: bool         # whether one channel's output audibly swells

    def __contains__(self, hz_apart):
        return self.hz_low <= hz_apart < self.hz_high


def zones_at(f_low):
    """The four zones for two tones whose lower one is at f_low. Each edge is a Hz
    difference: slow beats end at SLOW_BEAT_MAX_HZ, rough ends where roughness has
    fallen to half its peak, fading where it has fallen to a tenth. In ERBs the edges
    sit at different places at each pitch.

    >>> [round(z.hz_high) for z in zones_at(220)[:3]]
    [15, 59, 110]
    >>> [round(z.high, 2) for z in zones_at(220)[:3]]
    [0.3, 1.14, 2.02]
    """
    half, tenth = _falls_to_hz(f_low, 0.5), _falls_to_hz(f_low, 0.1)
    slow = min(SLOW_BEAT_MAX_HZ, half)
    edges = [0.0, slow, half, tenth, math.inf]
    in_erbs = [e if e in (0.0, math.inf) else band_separation(f_low, f_low + e)
               for e in edges]
    specs = [
        ("slow beats",
         f"both tones in one channel; it swells under {SLOW_BEAT_MAX_HZ} times a second, "
         "slowly enough to follow",
         "a wobble or throb you can count", True),
        ("rough",
         "both tones in one channel; the swell is too fast to follow but the nerve still "
         "fires with it",
         "a harsh, buzzy roughness", True),
        ("fading",
         "each tone sits near the edge of the other's channel, so the swell is shallow",
         "mild roughness, smoothing out", False),
        ("separate bands",
         "each tone in its own channel; every channel's output is steady",
         "two clean, separate notes", False),
    ]
    return tuple(Zone(name, edges[k], edges[k + 1], in_erbs[k], in_erbs[k + 1],
                      channels, heard_as, fluctuates)
                 for k, (name, channels, heard_as, fluctuates) in enumerate(specs))


def zone_of(f1, f2):
    """The Zone two tones at f1 and f2 Hz fall in."""
    hz_apart = abs(f2 - f1)
    return next(zone for zone in zones_at(min(f1, f2)) if hz_apart in zone)


def fluctuates_in_one_band(f1, f2):
    """True when two tones share a channel closely enough that its output audibly
    swells: heard as slow beats or roughness."""
    return zone_of(f1, f2).fluctuates


@dataclass(frozen=True)
class HarmonicPair:
    """Harmonic i of a base note at f1 Hz against harmonic j of an upper note at f2 Hz.
    Harmonic n is modelled at strength 1/n. With `level` (dB SPL of each note's
    fundamental), strengths are how loud each harmonic sounds instead (see strength)."""
    i: int
    j: int
    f1: float
    f2: float
    level: float = None

    @property
    def hz_apart(self):
        return abs(self.j * self.f2 - self.i * self.f1)

    @property
    def bands(self):
        """How many auditory filter widths (ERBs) apart the two harmonics are."""
        return band_separation(self.i * self.f1, self.j * self.f2)

    @property
    def locked(self):
        """True when the two harmonics coincide exactly (no beating at all)."""
        return self.hz_apart <= COINCIDENT_HZ

    @property
    def roughness(self):
        """Roughness of the pair as if both were equally loud pure tones, 0 to 1."""
        return roughness(self.i * self.f1, self.j * self.f2)

    @property
    def strength(self):
        """How loud the pair is: as loud as its quieter harmonic, 1/max(i, j). With a
        level, the quieter harmonic's loudness relative to a 1 kHz tone at that level
        (loudness.relative_loudness, ISO 226), each harmonic still at amplitude 1/n.

        >>> HarmonicPair(1, 2, 220, 330).strength
        0.5
        >>> round(HarmonicPair(1, 1, 82.4, 123.6, level=70).strength, 2)
        0.15
        """
        if self.level is None:
            return 1 / max(self.i, self.j)
        from helpers.loudness import relative_loudness
        return min(relative_loudness(1 / self.i, self.i * self.f1, self.level),
                   relative_loudness(1 / self.j, self.j * self.f2, self.level))

    @property
    def contribution(self):
        """The pair's share of total_roughness: its roughness weighted by its strength
        (Sethares weights each pair by its quieter partial)."""
        return self.roughness * self.strength


def harmonic_pairs(f1, f2, harmonics, level=None):
    """Every HarmonicPair of two notes, each with `harmonics` harmonics (weighted by
    loudness at `level` dB SPL when given)."""
    return [HarmonicPair(i, j, f1, f2, level)
            for i in range(1, harmonics + 1) for j in range(1, harmonics + 1)]


def nearest_pairs(f1, f2, harmonics, anchor="base", level=None):
    """For each harmonic of the anchor note ("base" = f1 or "upper" = f2), the pair it
    makes with the other note's nearest harmonic.

    >>> [(p.i, p.j) for p in nearest_pairs(220, 330, 4)]          # a fifth
    [(1, 1), (2, 1), (3, 2), (4, 3)]
    """
    ks = range(1, harmonics + 1)
    if anchor == "base":
        return [HarmonicPair(i, min(ks, key=lambda j: abs(j * f2 - i * f1)), f1, f2, level)
                for i in ks]
    return [HarmonicPair(min(ks, key=lambda i: abs(j * f2 - i * f1)), j, f1, f2, level)
            for j in ks]


def total_roughness(f1, f2, harmonics, low="sethares", level=None):
    """Total roughness of two notes at f1 and f2 Hz, each with `harmonics` harmonics at
    strength 1/n: the sum of every HarmonicPair's contribution (its roughness weighted
    by its quieter harmonic's strength). In ROUGHNESS_UNIT; can exceed 1, because
    several rough pairs add up.

    `low` picks how roughness is extrapolated below MEASURED_FROM_HZ (see roughest_hz).
    With `level` (dB SPL of each note's fundamental), each harmonic is weighted by how
    loud it sounds (loudness.relative_loudness: 1 = a 1 kHz tone at `level`) instead of
    by 1/n, and a pair by its quieter harmonic as before.

    >>> round(total_roughness(220, 330, 6), 3) == round(sum(
    ...     p.contribution for p in harmonic_pairs(220, 330, 6)), 3)
    True
    """
    pairs = harmonic_pairs(f1, f2, harmonics, level)
    if low == "sethares":
        return sum(pair.contribution for pair in pairs)
    return sum(roughness(p.i * p.f1, p.j * p.f2, low) * p.strength for p in pairs)


def chord_roughness(freqs, harmonics, low="sethares", level=None):
    """Roughness between the notes of a chord: total_roughness for every pair of notes,
    added up, and the number of pairs (more notes make more pairs, so compare chords per
    pair). Roughness within one note is left out: it doesn't depend on tuning.

    >>> total, pairs = chord_roughness([110, 165, 220], 6)
    >>> pairs, round(total, 3) == round(total_roughness(110, 165, 6)
    ...     + total_roughness(110, 220, 6) + total_roughness(165, 220, 6), 3)
    (3, True)
    """
    pairs = [(a, b) for k, a in enumerate(freqs) for b in freqs[k + 1:]]
    return sum(total_roughness(a, b, harmonics, low, level) for a, b in pairs), len(pairs)


if __name__ == "__main__":
    import doctest
    doctest.testmod(verbose=False)
    for note, hz in (("A1", 55), ("A3", 220), ("A5", 880)):
        print(f"{note}: roughest {roughest_hz(hz):.0f} Hz apart")
        for zone in zones_at(hz):
            print(f"  {zone.name:15} {zone.hz_low:5.0f}-{zone.hz_high:5.0f} Hz "
                  f"({zone.low:.2f}-{zone.high:.2f} ERB): {zone.heard_as}")
