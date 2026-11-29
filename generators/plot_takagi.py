#!/usr/bin/env python3
"""Stacking strings an octave apart, each half as loud: the Takagi (blancmange) curve.

A string plucked at its middle and watched at its middle moves in a triangle wave: the
middle travels at a steady speed from where it was plucked to the opposite side and back
(helpers/strings.py gives exactly this once enough modes are added). Measure how far the
middle has moved from where it was plucked, and over one cycle you get a single tent:
0 at the start, highest halfway, 0 again at the end.

Now add a second string an octave higher (two tents in the same time) at half the
height, a third two octaves up (four tents) at a quarter, and so on. The sum,

    T(t) = s(t) + s(2t)/2 + s(4t)/4 + s(8t)/8 + ...     (s = one tent per cycle)

is the Takagi curve, also called the blancmange curve (Takagi, 1903). Each new string
adds smaller tents on top of every slope, so the curve is made of triangles inside
triangles. In the limit it's continuous everywhere but has no slope anywhere: there is
no point on it where you could draw a tangent. It's a fractal.

It's self-similar in an exact sense: its left half, rescaled to full size, is the whole
curve plus a straight ramp. In symbols T(t/2) = t/2 + T(t)/2 for t from 0 to 1, and
zooming in again repeats it. The right-hand panels show this: zoom in, take away the
ramp, scale back up, and it lands exactly on the whole curve.

Why halving? With each octave a quarter as loud (--weight 0.25) the tents fill in
smoothly and the sum is a plain parabola, exactly 2t(1 - t). Anything above a
quarter keeps the corners, and the curve gets rougher as the weight rises toward 1.

How this relates to the power chord chart's pickup trace: there, three strings at
2 : 3 : 4 give peaks that pile up where the strings' cycles coincide, tallest at whole
cycles, then halves, then thirds and quarters. That's a few levels of the same nesting.
The Takagi curve is what you get when the nesting keeps going forever.

Real strings don't do this exactly: no instrument has a string at every octave with
each half as loud, and real strings are damped and slightly stiff. The point is the
shape a stack of octaves heads toward.

Run with --help for the options. Requires matplotlib.
"""
import argparse
from fractions import Fraction

import numpy as np

from helpers.chart_style import BASE_COLOR, GRID, INK, INK_2, UPPER_COLOR, tidy_axes
from helpers.cli import add_output_args, finish, pyplot
from helpers.notes import note_name
from helpers.strings import LOW_E_HZ

DEFAULT_LEVELS = 6           # strings shown building the curve, one row each
DEFAULT_WEIGHT = 0.5         # each octave's height relative to the one below
FULL_LEVELS = 30             # strings added for "the whole curve": far below a pixel
ZOOMS = 3                    # zoom panels: halves, quarters, eighths
POINTS = 4097                # samples per panel: 2^12 + 1 lands on every corner shown


def tent(t):
    """One tent per cycle: how far a middle-plucked string's middle is from where it was
    plucked, as a fraction of the way across and back, 0 to 1/2. This is the distance
    from t to the nearest whole number.

    >>> [float(tent(t)) for t in (0, 0.25, 0.5, 0.75, 1)]
    [0.0, 0.25, 0.5, 0.25, 0.0]
    """
    t = np.asarray(t, dtype=float)
    return np.abs(t - np.round(t))


def takagi(t, levels, weight=DEFAULT_WEIGHT):
    """The sum of `levels` strings an octave apart, the n-th (from 0) at weight^n height.

    >>> round(float(takagi(1 / 3, 40)), 6)      # the curve's highest point: 2/3 at t = 1/3
    0.666667
    >>> t = np.linspace(0, 1, 9)                   # weight 1/4 gives a parabola
    >>> bool(np.allclose(takagi(t, 40, 0.25), 2 * t * (1 - t)))
    True
    """
    t = np.asarray(t, dtype=float)
    return sum(weight ** n * tent(2 ** n * t) for n in range(levels))


def zoom_ramp(t, m, weight):
    """The straight ramp left over when the curve's first 1/2^m is rescaled to full width:
    T(t / 2^m) = ramp + weight^m T(t), with ramp = t * sum(weight^i / 2^(m - i), i < m).

    >>> t = np.linspace(0, 1, 5)
    >>> lhs = takagi(t / 4, 40)
    >>> rhs = zoom_ramp(t, 2, 0.5) + 0.25 * takagi(t, 40)
    >>> bool(np.allclose(lhs, rhs))
    True
    """
    return np.asarray(t) * sum(weight ** i / 2 ** (m - i) for i in range(m))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=("Chart how strings stacked an octave apart, each half as loud, add up "
                     "to the Takagi (blancmange) curve, a fractal."),
        epilog=(
            "examples:\n"
            "  python3 -m generators.plot_takagi                  # 6 strings, halving\n"
            "  python3 -m generators.plot_takagi -n 8             # build it from 8 strings\n"
            "  python3 -m generators.plot_takagi -w 0.25          # quartering: a smooth parabola\n"
            "  python3 -m generators.plot_takagi -w 0.7           # rougher than Takagi\n"
            "  python3 -m generators.plot_takagi --show"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("-n", "--levels", type=int, default=DEFAULT_LEVELS, metavar="N",
                        help="strings shown building the curve, 2 to 10 (default: %(default)s)")
    parser.add_argument("-w", "--weight", type=float, default=DEFAULT_WEIGHT, metavar="W",
                        help="each octave's height relative to the one below, 0.1 to 0.9; "
                             "0.5 is the Takagi curve (default: %(default)s)")
    add_output_args(parser, "takagi_curve.png")
    args = parser.parse_args(argv)
    if not 2 <= args.levels <= 10:
        parser.error("--levels must be between 2 and 10")
    if not 0.1 <= args.weight <= 0.9:
        parser.error("--weight must be between 0.1 and 0.9")
    return args


def height_text(h):
    """A height as a fraction when it's 1 over a whole number: 0.125 -> '1/8'.

    >>> height_text(0.125), height_text(0.7 ** 2)
    ('1/8', '0.49×')
    """
    frac = Fraction(h).limit_denominator(10 ** 7)
    if frac.numerator == 1 and abs(float(frac) - h) < 1e-12:
        return f"1/{frac.denominator}"
    return f"{h:.3g}×"


def weight_text(w):
    """0.5 -> 'half', 0.25 -> 'a quarter', otherwise the number."""
    return {0.5: "half", 0.25: "a quarter"}.get(w, f"{w:g}×")


def main(argv=None):
    args = parse_args(argv)
    plt = pyplot(args)

    n, w = args.levels, args.weight
    t = np.linspace(0, 1, POINTS)
    full = takagi(t, FULL_LEVELS, w)
    top = full.max() * 1.08
    is_takagi = w == 0.5

    ROW_H, HEAD_H, FOOT_H = 0.95, 1.5, 1.0
    fig_h = max(ROW_H * n, 6.2) + HEAD_H + FOOT_H
    fig = plt.figure(figsize=(15, fig_h), facecolor="white")
    outer = fig.add_gridspec(1, 2, width_ratios=[1, 1.15], wspace=0.12, left=0.13,
                             right=0.98, top=1 - HEAD_H / fig_h, bottom=FOOT_H / fig_h)
    left = outer[0].subgridspec(n, 1, hspace=0.35)
    right = outer[1].subgridspec(2, ZOOMS, height_ratios=[1.5, 1], hspace=0.5, wspace=0.25)

    # --- Left: build the curve one string at a time. ---
    running = np.zeros_like(t)
    for k in range(n):
        layer = w ** k * tent(2 ** k * t)
        running = running + layer
        ax = fig.add_subplot(left[k, 0])
        ax.fill_between(t, running - layer, running, color=BASE_COLOR, alpha=0.18, lw=0)
        ax.plot(t, running, color=INK, lw=1.4)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, top)
        ax.set_yticks([])
        tidy_axes(ax)
        ax.tick_params(labelbottom=k == n - 1, labelsize=8.5)
        name = note_name(LOW_E_HZ * 2 ** k)
        if k == 0:
            what, detail = f"string 1 ({name})", "one tent per cycle"
        else:
            height = "half" if is_takagi and k == 1 else height_text(w ** k)
            what = f"+ string {k + 1} ({name})"
            detail = f"{2 ** k} tents, {height} as tall"
        ax.text(-0.03, 0.62, what, transform=ax.transAxes, ha="right", va="center",
                fontsize=10, color=INK)
        ax.text(-0.03, 0.25, detail, transform=ax.transAxes, ha="right", va="center",
                fontsize=8.5, color=INK_2)
        if k == 0:
            ax.set_title("Adding strings an octave apart (shaded: the newest string)",
                         fontsize=10.5, color=INK, loc="left", pad=8)
        if k == n - 1:
            ax.set_xlabel("time, in cycles of string 1", fontsize=9.5, color=INK_2)

    # --- Right, top: the whole curve. ---
    axf = fig.add_subplot(right[0, :])
    axf.plot(t, full, color=INK, lw=0.9)
    axf.set_xlim(0, 1)
    axf.set_ylim(0, top)
    tidy_axes(axf, xlabel="time, in cycles of string 1", keep_left=True)
    axf.spines["left"].set_color(GRID)
    axf.tick_params(labelsize=8.5)
    for m in range(1, ZOOMS + 1):
        edge = 1 / 2 ** m
        axf.axvspan(0, edge, color=UPPER_COLOR, alpha=0.06 + 0.04 * m, lw=0)
        axf.text(edge, top * 0.97, f"zoom {m}", ha="right", va="top", fontsize=8,
                 color=UPPER_COLOR)
    curve = "the Takagi (blancmange) curve" if is_takagi else f"weight {w:g}"
    axf.set_title(f"{FULL_LEVELS} strings added: {curve}", fontsize=10.5, color=INK,
                  loc="left", pad=8)
    if is_takagi:
        axf.annotate("highest point: 2/3, at 1/3", (1 / 3, 2 / 3), xytext=(0.5, 0.18),
                     fontsize=8.5, color=INK_2, arrowprops=dict(arrowstyle="-", color=INK_2,
                                                                 lw=0.7))

    # --- Right, bottom: zoom in, remove the ramp, scale up: the whole curve again. ---
    for m in range(1, ZOOMS + 1):
        ax = fig.add_subplot(right[1, m - 1])
        zoomed = takagi(t / 2 ** m, FULL_LEVELS, w)
        rescaled = (zoomed - zoom_ramp(t, m, w)) / w ** m
        ax.plot(t, full, color=GRID, lw=4, solid_capstyle="round")
        ax.plot(t, rescaled, color=UPPER_COLOR, lw=0.9)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, top)
        ax.set_yticks([])
        tidy_axes(ax)
        ax.set_xticks([0, 1], ["0", f"1/{2 ** m}"])
        ax.tick_params(labelsize=8.5)
        gap = np.abs(rescaled - full).max()
        match = "matches the whole exactly" if gap < 1e-9 else f"off by up to {gap:.1g}"
        ax.set_title(f"zoom {m}: the first 1/{2 ** m},\nramp removed, ×{1 / w ** m:g} taller\n"
                     f"{match}", fontsize=9, color=INK, loc="left", pad=6, linespacing=1.25)

    speeds = ", ".join(f"{2 ** k}×" for k in range(4))
    fig.suptitle("Strings an octave apart, each " + weight_text(w) + " as tall: "
                 + ("the Takagi curve, a fractal" if is_takagi else f"weight {w:g}"),
                 fontsize=15, color=INK, y=1 - 0.3 / fig_h)
    fig.text(0.5, 1 - 0.72 / fig_h,
             "A string plucked at its middle moves its middle in a triangle wave: one tent "
             "per cycle. Each string added runs at double the speed (" + speeds
             + " ...) and " + weight_text(w) + " the height,\nso it puts smaller tents on "
             "every slope. Grey (right, below): the whole curve. Orange: a zoomed-in piece, "
             "straightened and scaled up. They coincide.",
             ha="center", va="top", fontsize=10, color=INK_2, linespacing=1.4)
    fig.text(0.13, 0.12 / fig_h,
             "Height: how far each string's middle is from where it was plucked, as a "
             "fraction of the way across and back. Note names: string 1 taken as a guitar's "
             "low E, for scale.\nIdealised: no real instrument has a string at every octave, "
             "each exactly this much quieter; real strings are damped and slightly stiff."
             + ("" if is_takagi else " Weight 0.5 is the Takagi curve; 0.25 is a smooth "
                "parabola."),
             fontsize=8.5, color=INK_2, va="bottom", linespacing=1.4)
    finish(fig, args)


if __name__ == "__main__":
    main()
