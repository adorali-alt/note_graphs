"""Shared data for the chart generators: standard 5-limit just intonation vs equal
temperament, the chords, and the defaults the charts share.

The model of how the ear hears intervals (ERB filter widths, roughness) is in hearing.py.

Edit this one file to change a ratio and every chart follows. Common alternatives for
the choices below:
  * major second 10/9;
  * minor seventh 16/9 (two stacked fourths, 996 cents, close to equal temperament) or
    7/4 (the "harmonic seventh", 969 cents: the 7th harmonic, which real notes contain).
    9/5 (1018 cents) is the 5-limit choice used here; it makes equal temperament look
    18 cents off, where 16/9 would be 4;
  * tritone: 45/32 here is the augmented fourth (590 cents); the 5-limit diminished
    fifth is 64/45 (610 cents), and 7/5 is the septimal tritone.
Keys are case-sensitive: m = minor, M = major, P = perfect, TT = tritone. The tritone
is not keyed "A4" (augmented fourth) because that reads as the note A4.
"""
from dataclasses import dataclass
from fractions import Fraction

# Default near-miss tolerance for the waveform repeat chart, in cycles (1 cycle = 360
# degrees). Change it here; the scripts' defaults, help text and examples all follow.
DEFAULT_TOLERANCE = 0.05

# Base note in Hz (the A below middle C) for anything that needs real frequencies: the
# beating chart's default, and the beat rates in the waveform repeat chart.
BASE_HZ = 220.0

# Harmonics per note that are loud enough to matter. Both charts model harmonic n at 1/n
# the strength of the note (harmonic 1 is the note itself, harmonic 2 its first
# overtone). The beating chart uses this many per note by default, and the repeat chart
# greys out slow beats between harmonics above this one. Real instruments vary: bright
# sounds (brass, strings, distorted guitar) have strong harmonics well above the 6th.
HARMONICS = 6


@dataclass(frozen=True)
class Interval:
    """An interval above a base note: its just-intonation ratio, and its size in
    equal-tempered semitones (from which the equal-tempered ratio is computed).

    >>> fifth = INTERVALS_BY_KEY["P5"]
    >>> fifth.text, fifth.p, fifth.q, fifth.complexity, round(fifth.equal, 5)
    ('3/2', 3, 2, 6, 1.49831)
    >>> INTERVALS_BY_KEY["m3"].slug, INTERVALS_BY_KEY["M3"].slug
    ('minor_third', 'major_third')
    """
    key: str            # short name, case-sensitive: m = minor, M = major, P = perfect...
    name: str
    just: Fraction      # just-intonation ratio, in lowest terms
    semitones: int      # equal-tempered size

    @property
    def equal(self):
        """Equal-tempered ratio, 2 ** (semitones / 12)."""
        return 2 ** (self.semitones / 12)

    @property
    def p(self):
        """Numerator of the just ratio: the upper note's cycles in one repeat."""
        return self.just.numerator

    @property
    def q(self):
        """Denominator of the just ratio: the base note's cycles in one repeat."""
        return self.just.denominator

    @property
    def text(self):
        return f"{self.p}/{self.q}"

    @property
    def complexity(self):
        """p x q: how the charts order intervals, simplest first."""
        return self.p * self.q

    @property
    def slug(self):
        """A file-name-safe name, from the interval's name, not its key: 'm3' and 'M3'
        would clash on case-insensitive file systems such as macOS's default."""
        return self.name.lower().replace(" ", "_")


INTERVALS = [Interval(key, name, Fraction(just), semitones) for key, name, just, semitones in [
    ("P1", "Unison",           "1/1",    0),
    ("m2", "Minor Second",     "16/15",  1),
    ("M2", "Major Second",     "9/8",    2),
    ("m3", "Minor Third",      "6/5",    3),
    ("M3", "Major Third",      "5/4",    4),
    ("P4", "Fourth",           "4/3",    5),
    ("TT", "Augmented Fourth", "45/32",  6),
    ("P5", "Fifth",            "3/2",    7),
    ("m6", "Minor Sixth",      "8/5",    8),
    ("M6", "Major Sixth",      "5/3",    9),
    ("m7", "Minor Seventh",    "9/5",   10),
    ("M7", "Major Seventh",    "15/8",  11),
    ("P8", "Octave",           "2/1",   12),
]]
INTERVALS_BY_KEY = {iv.key: iv for iv in INTERVALS}
INTERVAL_KEYS = [iv.key for iv in INTERVALS[1:]]          # every key except the unison


def simplest_first(intervals):
    """The intervals sorted by complexity (p x q), simplest ratio first, as the charts
    show them."""
    return sorted(intervals, key=lambda iv: iv.complexity)


@dataclass(frozen=True)
class Chord:
    """Three or more notes, given as intervals above the lowest note."""
    name: str
    keys: tuple         # interval keys from INTERVALS, lowest note first ("P1")

    @property
    def intervals(self):
        return [INTERVALS_BY_KEY[k] for k in self.keys]


# Chords for the waveform repeat chart. A power chord is root, fifth and octave
# (2 : 3 : 4); a major triad is root, major third and fifth (4 : 5 : 6); a minor triad
# is root, minor third and fifth (10 : 12 : 15).
CHORDS = [
    Chord("Power Chord", ("P1", "P5", "P8")),
    Chord("Major Triad", ("P1", "M3", "P5")),
    Chord("Minor Triad", ("P1", "m3", "P5")),
]
