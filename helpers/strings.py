"""An ideal plucked string: its modes and how strongly a pluck excites each one.

A string pinned at both ends vibrates in modes: mode k has k half-sine loops along the
string and vibrates at k times the fundamental. A pluck of height 1 at fraction p of the
length (the string pulled into a triangle) excites each mode by the triangle's Fourier
sine coefficient. The string is ideal: perfectly flexible (so modes are exact multiples)
and undamped. Positions along the string run from 0 to 1, end to end.
"""
import math

import numpy as np

LOW_E_HZ = 440 * 2 ** (-29 / 12)        # E2, a guitar's open low E string: 82.41 Hz


def pluck_amplitudes(p, n):
    """Amplitudes of modes 1..n for an ideal pluck of height 1 at fraction p of the
    length: 2 sin(k pi p) / (k^2 pi^2 p (1 - p)). Negative means the mode starts
    upside down; zero means the pluck is at one of the mode's still points.

    >>> [round(a, 3) for a in pluck_amplitudes(0.5, 4)]
    [0.811, 0.0, -0.09, -0.0]
    """
    return [2 * math.sin(k * math.pi * p) / (k * k * math.pi ** 2 * p * (1 - p))
            for k in range(1, n + 1)]


def mode_shape(k, x):
    """Mode k's shape along the string (x from 0 to 1): k half-sine loops."""
    return np.sin(k * np.pi * np.asarray(x))


def triangle(p, x):
    """The plucked shape: height 1 at p, straight lines to the pinned ends."""
    x = np.asarray(x)
    return np.where(x <= p, x / p, (1 - x) / (1 - p))


def displacement(amps, x, t):
    """The string's shape at time t (in cycles of its own fundamental): every mode
    swinging at its own frequency, added up. x may be one point or an array."""
    total = 0
    for k, a in enumerate(amps, start=1):
        total = total + a * math.cos(2 * math.pi * k * t) * mode_shape(k, x)
    return total
