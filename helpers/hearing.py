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
  * Loudness is ignored: every frequency counts equally, although the ear is much less
    sensitive at low frequencies (ISO 226 equal-loudness contours), which overstates
    low-register roughness. Harmonic n is assumed to have strength 1/n.
  * The curve describes pairs of pure tones. Other sounds peak elsewhere: for a tone
    whose loudness is wobbled (amplitude-modulated), roughness peaks near 70 wobbles a
    second at 1 kHz.
  * Plomp and Levelt measured down to about 125 Hz; below that (the bottom octave and a
    half of the piano) the curve is extrapolated, so A1 and A2 results are the least
    certain.
  * Plomp and Levelt reported their measurements relative to the critical-band widths
    of their day; Sethares' refit turns them into Hz with its own frequency scaling,
    which is what is used here.
"""
import math
from dataclasses import dataclass

__all__ = ["ROUGHNESS_UNIT", "COINCIDENT_HZ", "SLOW_BEAT_MAX_HZ", "Zone", "HarmonicPair",
           "erb", "band_separation", "hz_for_bands", "roughness", "roughest_hz", "zones_at",
           "zone_of", "fluctuates_in_one_band", "harmonic_pairs", "nearest_pairs",
           "total_roughness"]

# What a roughness of 1 means, everywhere roughness is reported. Not a physical unit
# (psychoacoustics uses the asper); a relative score that is comparable across charts.
ROUGHNESS_UNIT = "1 = two equally loud pure tones at the roughest spacing"

COINCIDENT_HZ = 1e-6         # two harmonics closer than this are exactly on top: locked

# Below about 15 swells a second the ear follows each one (beats you can count); above
# it, they blur into roughness (Zwicker and Fastl).
SLOW_BEAT_MAX_HZ = 15


# ---- Auditory filter width ----------------------------------------------------------------

_ERB_A, _ERB_B = 24.7, 24.7 * 4.37 / 1000      # erb(hz) = _ERB_A + _ERB_B * hz


def erb(hz):
    """Equivalent rectangular bandwidth of the auditory filter centred at hz, in Hz
    (Glasberg and Moore, 1990)."""
    return _ERB_A + _ERB_B * hz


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


# ---- Roughness of one pair of pure tones (Sethares 1993) ----------------------------------

_B1, _B2 = 3.51, 5.75        # how fast roughness rises and fades
_D_STAR, _S1, _S2 = 0.24, 0.0207, 18.96   # how the curve stretches with pitch
_Y_PEAK = math.log(_B2 / _B1) / (_B2 - _B1)
_PEAK = math.exp(-_B1 * _Y_PEAK) - math.exp(-_B2 * _Y_PEAK)


def _scale(f_low):
    """Sethares' stretch factor for a pair whose lower tone is at f_low: the curve is
    wider (in Hz) for higher tones."""
    return _D_STAR / (_S1 * f_low + _S2)


def roughness(f1, f2):
    """How rough two equally loud pure tones at f1 and f2 Hz sound, 0 to 1: 0 when they
    coincide, 1 at the roughest spacing for that pitch, fading towards 0 once they are
    well apart.

    >>> round(roughness(220, 220), 2), round(roughness(220, 220 + roughest_hz(220)), 2)
    (0.0, 1.0)
    """
    y = _scale(min(f1, f2)) * abs(f2 - f1)
    return (math.exp(-_B1 * y) - math.exp(-_B2 * y)) / _PEAK


def roughest_hz(f_low):
    """How far apart, in Hz, two pure tones are when roughest, for a lower tone at
    f_low."""
    return _Y_PEAK / _scale(f_low)


def _falls_to_hz(f_low, level):
    """The Hz difference beyond the peak where roughness has fallen to `level`."""
    lo, hi = _Y_PEAK, 20.0
    for _ in range(60):
        mid = (lo + hi) / 2
        value = (math.exp(-_B1 * mid) - math.exp(-_B2 * mid)) / _PEAK
        lo, hi = (mid, hi) if value > level else (lo, mid)
    return lo / _scale(f_low)


# ---- Zones: what a separation sounds like ------------------------------------------------

@dataclass(frozen=True)
class Zone:
    """A range of separations that all sound the same way, for one pitch."""
    name: str
    hz_low: float            # inclusive, Hz apart
    hz_high: float           # exclusive, Hz apart
    low: float               # the same edges in ERBs, for drawing
    high: float
    channels: str            # what the ear's channels are doing
    heard_as: str            # what that sounds like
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


# ---- Harmonics ----------------------------------------------------------------------------

@dataclass(frozen=True)
class HarmonicPair:
    """Harmonic i of a base note at f1 Hz against harmonic j of an upper note at f2 Hz.
    Harmonic n is modelled at strength 1/n."""
    i: int
    j: int
    f1: float
    f2: float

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
        """How loud the pair is: as loud as its quieter harmonic, 1/max(i, j)."""
        return 1 / max(self.i, self.j)

    @property
    def contribution(self):
        """The pair's share of total_roughness: its roughness weighted by its strength
        (Sethares weights each pair by its quieter partial)."""
        return self.roughness * self.strength


def harmonic_pairs(f1, f2, harmonics):
    """Every HarmonicPair of two notes, each with `harmonics` harmonics."""
    return [HarmonicPair(i, j, f1, f2)
            for i in range(1, harmonics + 1) for j in range(1, harmonics + 1)]


def nearest_pairs(f1, f2, harmonics, anchor="base"):
    """For each harmonic of the anchor note ("base" = f1 or "upper" = f2), the pair it
    makes with the other note's nearest harmonic.

    >>> [(p.i, p.j) for p in nearest_pairs(220, 330, 4)]          # a fifth
    [(1, 1), (2, 1), (3, 2), (4, 3)]
    """
    ks = range(1, harmonics + 1)
    if anchor == "base":
        return [HarmonicPair(i, min(ks, key=lambda j: abs(j * f2 - i * f1)), f1, f2)
                for i in ks]
    return [HarmonicPair(min(ks, key=lambda i: abs(j * f2 - i * f1)), j, f1, f2)
            for j in ks]


def total_roughness(f1, f2, harmonics):
    """Total roughness of two notes at f1 and f2 Hz, each with `harmonics` harmonics at
    strength 1/n: the sum of every HarmonicPair's contribution (its roughness weighted
    by its quieter harmonic's strength). In ROUGHNESS_UNIT; can exceed 1, because
    several rough pairs add up."""
    return sum(pair.contribution for pair in harmonic_pairs(f1, f2, harmonics))


if __name__ == "__main__":
    import doctest
    doctest.testmod(verbose=False)
    for note, hz in (("A1", 55), ("A3", 220), ("A5", 880)):
        print(f"{note}: roughest {roughest_hz(hz):.0f} Hz apart")
        for zone in zones_at(hz):
            print(f"  {zone.name:15} {zone.hz_low:5.0f}-{zone.hz_high:5.0f} Hz "
                  f"({zone.low:.2f}-{zone.high:.2f} ERB): {zone.heard_as}")
