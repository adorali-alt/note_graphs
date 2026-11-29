#!/usr/bin/env python3
"""What a plucked string is doing: its modes, each vibrating on its own, and their sum.

A string pinned at both ends can only hold shapes that fit a whole number of loops
between the ends. Mode n has n loops and n - 1 still points (nodes); its wavelength is
1/n of mode 1's, so it vibrates n times as fast. Those frequencies, 1x, 2x, 3x ... the
fundamental, are the harmonic series: harmonic n is the string swinging in n loops.

A pluck pulls the string into a triangle, which no single mode can make. The triangle is
a sum of modes (Fourier), and once the string is let go every mode vibrates at its own
frequency, independently; the string's actual shape is their sum. Seen in slow motion,
that sum is a kink running back and forth along the string. Every mode completes a whole
number of cycles in one cycle of mode 1, so the sum repeats at the fundamental's rate:
that's the pitch you hear, and the GIF loops after exactly one fundamental cycle.

How much of each mode a pluck makes depends on where it is: an ideal pluck at fraction p
of the length gives mode n an amplitude in proportion to sin(n pi p) / n^2. A mode with a
still point where the string is plucked isn't excited at all (pluck at the middle, and
every even mode is missing).

The chart draws:
  * one row per mode, its shape scaled to fill the row so even quiet modes are visible
    (its true strength, relative to mode 1, is printed beside it), with its still points
    marked, and a dial that turns once per cycle of that mode;
  * the bottom row: the sum of those modes at their true sizes, the string itself, with
    the plucked triangle it started from drawn dashed. With only a few modes the sum
    rounds off the triangle's corner; a real string has many more modes (try -n 12).

The motion is slowed down enormously: one cycle of a real low E string takes 1/82 of a
second. Damping is left out, so the string rings forever, and the string is ideal
(perfectly flexible), so its modes are exact multiples; stiff piano strings run sharp.

Run with --help for the options. Requires matplotlib.
"""
import argparse
import math

import numpy as np

from helpers.chart_style import BASE_COLOR, GRID, INK, INK_2, tidy_axes
from helpers.cli import add_output_args, finish_animation, output_path, pyplot
from helpers.notes import ordinal
from helpers.strings import mode_shape, pluck_amplitudes, triangle

DEFAULT_MODES = 6
DEFAULT_PLUCK = 0.2          # a fifth of the way along: mode 5 has a still point there
SILENT = 1e-9                # a mode weaker than this (relative to the pluck) isn't excited
POINTS = 400                 # points along the string


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=("Animate a plucked string: each of its modes vibrating on its own, "
                     "and their sum, the string's actual shape."),
        epilog=(
            "examples:\n"
            "  python3 -m generators.plot_string               # 6 modes, plucked at 0.2\n"
            "  python3 -m generators.plot_string -p 0.5        # plucked at the middle: no even modes\n"
            "  python3 -m generators.plot_string -n 12         # more modes, a sharper corner\n"
            "  python3 -m generators.plot_string --show        # play it in a window\n"
            "\n"
            "The GIF loops after one cycle of the fundamental (mode 1)."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("-n", "--modes", type=int, default=DEFAULT_MODES, metavar="N",
                        help="modes to show, 1 to 12 (default: %(default)s)")
    parser.add_argument("-p", "--pluck", type=float, default=DEFAULT_PLUCK, metavar="FRACTION",
                        help="where the string is plucked, as a fraction of its length from "
                             "the left end, between 0.05 and 0.95 (default: %(default)s)")
    parser.add_argument("--frames", type=int, default=96, metavar="N",
                        help="frames per fundamental cycle, 24 to 400 (default: %(default)s)")
    parser.add_argument("--fps", type=int, default=24,
                        help="frames per second in the GIF (default: %(default)s, so one "
                             "cycle lasts --frames / --fps seconds)")
    add_output_args(parser, "string_modes.gif")
    args = parser.parse_args(argv)
    if not 1 <= args.modes <= 12:
        parser.error("--modes must be between 1 and 12")
    if not 0.05 <= args.pluck <= 0.95:
        parser.error("--pluck must be between 0.05 and 0.95")
    if not 24 <= args.frames <= 400:
        parser.error("--frames must be between 24 and 400")
    if not 1 <= args.fps <= 60:
        parser.error("--fps must be between 1 and 60")
    if not args.show and output_path(args).suffix.lower() != ".gif":
        parser.error("the output must be a .gif file")
    return args


def main(argv=None):
    args = parse_args(argv)
    plt = pyplot(args)
    from matplotlib.animation import FuncAnimation
    from matplotlib.patches import Circle

    n, p = args.modes, args.pluck
    x = np.linspace(0, 1, POINTS)
    amps = pluck_amplitudes(p, n)
    loudest = max(abs(a) for a in amps)
    silent = [abs(a) < SILENT * loudest for a in amps]

    ROW_H, SUM_H, HEAD_H, FOOT_H = 0.78, 2.1, 1.25, 0.95      # inches
    fig_h = ROW_H * n + SUM_H + HEAD_H + FOOT_H
    fig = plt.figure(figsize=(11, fig_h), facecolor="white")
    grid = fig.add_gridspec(n + 1, 2, height_ratios=[ROW_H] * n + [SUM_H],
                            width_ratios=[9, 1], hspace=0.35, wspace=0.05,
                            left=0.25, right=0.97, top=1 - HEAD_H / fig_h,
                            bottom=FOOT_H / fig_h)

    def dial(ax):
        """A clock face whose hand turns once per cycle; returns the hand's line."""
        ax.add_patch(Circle((0, 0), 1, facecolor="white", edgecolor=GRID, lw=1))
        ax.plot([0], [0], "o", ms=2.5, color=INK)
        ax.set_xlim(-1.25, 1.25)
        ax.set_ylim(-1.25, 1.25)
        ax.set_aspect("equal")
        ax.axis("off")
        hand, = ax.plot([0, 0], [0, 0.85], color=INK, lw=1.6, solid_capstyle="round")
        return hand

    rows = []        # (line, hand, k, amplitude sign) for each sounding mode
    for k in range(1, n + 1):
        ax = fig.add_subplot(grid[k - 1, 0])
        ax.axhline(0, color=GRID, lw=0.8, zorder=0)
        ax.set_xlim(0, 1)
        ax.set_ylim(-1.3, 1.3)
        ax.axis("off")
        nodes = [m / k for m in range(1, k)]
        mute = silent[k - 1]
        colour = GRID if mute else BASE_COLOR
        envelope = mode_shape(k, x)
        if mute:        # never excited: show its shape as an outline, the string stays still
            ax.plot(x, envelope, x, -envelope, color=GRID, lw=0.9, ls="--", zorder=1)
        else:
            ax.fill_between(x, -envelope, envelope, color=colour, alpha=0.08, lw=0)
        ax.plot(nodes, [0] * len(nodes), "o", ms=3.5, color=INK_2, zorder=3)
        ax.plot([0, 1], [0, 0], "s", ms=4, color=INK, zorder=3)
        line, = ax.plot(x, 0 * x if mute else envelope, color=colour, lw=2, zorder=2)

        name = "mode 1 (the fundamental)" if k == 1 else f"mode {k}: {k}× as fast"
        ax.text(-0.03, 0.62, name, transform=ax.transAxes, ha="right", va="center",
                fontsize=10, color=INK)
        detail = ("silent: plucked at one of\nits still points" if mute else
                  f"{ordinal(k)} harmonic · strength {abs(amps[k - 1]) / abs(amps[0]):.2f}")
        ax.text(-0.03, 0.2, detail, transform=ax.transAxes, ha="right", va="center",
                fontsize=8.5, color=INK_2, linespacing=1.2)
        hand = dial(fig.add_subplot(grid[k - 1, 1]))
        rows.append((line, hand, k, 1 if amps[k - 1] >= 0 else -1, mute))

    # The sum: the string's real shape, at true scale.
    axs = fig.add_subplot(grid[n, 0])
    lim = 1.3
    axs.set_xlim(0, 1)
    axs.set_ylim(-lim, lim)
    axs.axhline(0, color=GRID, lw=0.8, zorder=0)
    axs.plot(x, triangle(p, x), ls="--", color=INK_2, lw=1, zorder=1)
    axs.text(p, 1.18, "plucked here", ha="center", va="center", fontsize=8.5,
             color=INK_2)
    axs.plot([0, 1], [0, 0], "s", ms=6, color=INK, zorder=3)
    string, = axs.plot(x, triangle(p, x), color=INK, lw=2.6, zorder=2)
    axs.set_yticks([])
    tidy_axes(axs)
    axs.set_xticks([0, p, 1], ["fixed end", f"{p:g}", "fixed end"])
    axs.text(-0.03, 0.62, "the string:\nall modes added", transform=axs.transAxes,
             ha="right", va="center", fontsize=11, color=INK, linespacing=1.2)
    axs.text(-0.03, 0.3, "true sizes; dashed = the\nshape it was plucked into",
             transform=axs.transAxes, ha="right", va="center", fontsize=8.5,
             color=INK_2, linespacing=1.2)
    ax_dial = fig.add_subplot(grid[n, 1])
    sum_hand = dial(ax_dial)
    ax_dial.text(0, -1.45, "the shape repeats\nonce per turn", ha="center", va="top",
                 fontsize=8, color=INK_2, linespacing=1.2)
    clock = axs.text(1, -0.2, "", transform=axs.transAxes, ha="right", va="top",
                     fontsize=9, color=INK_2)

    fig.suptitle(f"A plucked string: {n} mode{'s' * (n > 1)}, each vibrating on its own, "
                 "and their sum", fontsize=14, color=INK, y=1 - 0.28 / fig_h)
    fig.text(0.5, 1 - 0.62 / fig_h,
             "Mode n fits n loops between the fixed ends, so it vibrates n times as fast: "
             "these are the harmonics. The dials turn once per cycle of each mode.\n"
             "Mode rows are scaled to fill the row; the bottom row adds them at their "
             "true sizes, which is the string's actual shape.",
             ha="center", va="top", fontsize=10, color=INK_2, linespacing=1.4)
    fig.text(0.25, 0.12 / fig_h,
             "Dots on the mode rows mark still points (nodes). Hugely slowed down: one "
             "cycle of a low E string takes 1/82 s. Ideal string, no damping.\n"
             f"Only the first {n} modes are added, so the corner is rounded; a real "
             "pluck has many more" + (" (try -n 12)." if n < 12 else "."),
             fontsize=8.5, color=INK_2, va="bottom", linespacing=1.4)

    def hand_at(hand, turns):
        angle = 2 * math.pi * turns
        hand.set_data([0, 0.85 * math.sin(angle)], [0, 0.85 * math.cos(angle)])

    def draw(frame):
        t = frame / args.frames                     # fraction of one fundamental cycle
        total = np.zeros_like(x)
        for (line, hand, k, sign, mute), a in zip(rows, amps):
            swing = math.cos(2 * math.pi * k * t)
            if not mute:
                line.set_ydata(sign * swing * mode_shape(k, x))
            total += a * swing * mode_shape(k, x)
            hand_at(hand, 0 if mute else k * t)
        string.set_ydata(total)
        hand_at(sum_hand, t)
        clock.set_text(f"{t:.2f} of one fundamental cycle")
        return []

    draw(0)
    anim = FuncAnimation(fig, draw, frames=args.frames, interval=1000 / args.fps)
    finish_animation(anim, fig, args, args.fps)


if __name__ == "__main__":
    main()
