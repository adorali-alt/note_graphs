"""Turning numbers into musical labels."""
import math

NOTE_NAMES = ["C", "C♯", "D", "E♭", "E", "F", "F♯", "G", "A♭", "A", "B♭", "B"]
SHARP_NAMES = ["C", "C♯", "D", "D♯", "E", "F", "F♯", "G", "G♯", "A", "A♯", "B"]

# Major keys written with sharps (and C, with neither); the others are written with flats.
SHARP_KEYS = {"C", "G", "D", "A", "E", "B", "F♯"}


def note_name(hz, sharps=False):
    """Nearest equal-tempered note name with octave number (A4 = 440 Hz). Black keys are
    named as flats unless sharps is True.

    >>> note_name(220), note_name(44), note_name(14.67), note_name(207.65, sharps=True)
    ('A3', 'F1', 'B♭-1', 'G♯3')
    """
    midi = round(69 + 12 * math.log2(hz / 440))
    names = SHARP_NAMES if sharps else NOTE_NAMES
    return f"{names[midi % 12]}{midi // 12 - 1}"


def uses_sharps(hz):
    """Whether the major key on this note is written with sharps (E major: G♯, not A♭).

    >>> uses_sharps(82.41), uses_sharps(87.31)
    (True, False)
    """
    return note_name(hz).rstrip("-0123456789") in SHARP_KEYS


def ordinal(n):
    """1 -> '1st', 2 -> '2nd', 11 -> '11th', 23 -> '23rd'.

    >>> [ordinal(k) for k in (1, 2, 3, 4, 11, 12, 13, 21, 23)]
    ['1st', '2nd', '3rd', '4th', '11th', '12th', '13th', '21st', '23rd']
    """
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"
