"""Turning numbers into musical labels."""
import math

NOTE_NAMES = ["C", "C♯", "D", "E♭", "E", "F", "F♯", "G", "A♭", "A", "B♭", "B"]


def note_name(hz):
    """Nearest equal-tempered note name with octave number (A4 = 440 Hz).

    >>> note_name(220), note_name(44), note_name(14.67)
    ('A3', 'F1', 'B♭-1')
    """
    midi = round(69 + 12 * math.log2(hz / 440))
    return f"{NOTE_NAMES[midi % 12]}{midi // 12 - 1}"


def ordinal(n):
    """1 -> '1st', 2 -> '2nd', 11 -> '11th', 23 -> '23rd'.

    >>> [ordinal(k) for k in (1, 2, 3, 4, 11, 12, 13, 21, 23)]
    ['1st', '2nd', '3rd', '4th', '11th', '12th', '13th', '21st', '23rd']
    """
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"
