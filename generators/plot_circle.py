#!/usr/bin/env python3
"""Circular (pitch-class) number line: Just Scale vs Equal Temperament.

Angle = 360 * log2(ratio), so one octave is one full turn: the octave (2.0)
lands back on the unison (1.0), and equal temperament falls on twelve evenly
spaced 30-degree steps. Just intonation points drift off that grid. A ruler
around the rim (tick every 10 cents) and ghost spokes every 50 cents let you
read distances between points.

Usage:
    python3 -m generators.plot_circle              # saves plots/interval_circle.png
    python3 -m generators.plot_circle -o out.png   # choose the file name
    python3 -m generators.plot_circle --show       # open an interactive window instead

Requires matplotlib.
"""
import argparse
import math

from helpers.chart_style import EQUAL_COLOR, GRID, INK, INK_2, JUST_COLOR
from helpers.cli import add_output_args, finish, pyplot
from helpers.interval_data import INTERVALS

def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=("Plot just-intonation and equal-temperament intervals on a circular "
                     "number line: angle = 360 degrees x log2(ratio), so one octave is one "
                     "full turn. A ruler (tick every 10 cents) and ghost spokes (every 50 "
                     "cents) let you read distances between points."),
        epilog=("examples:\n"
                "  python3 -m generators.plot_circle\n"
                "  python3 -m generators.plot_circle -o circle.png\n"
                "  python3 -m generators.plot_circle --show"),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    add_output_args(parser, "interval_circle.png")
    args = parser.parse_args(argv)
    return args


def main(argv=None):
    args = parse_args(argv)
    plt = pyplot(args)

    data = [(iv.key, float(iv.just), iv.equal) for iv in INTERVALS]
    FRACS = [iv.text for iv in INTERVALS]

    R_JUST, R_EQ = 1.0, 0.78          # two concentric rings
    R_RULER = 1.17                    # radius of the cents ruler (the angular axis)
    MINOR_COLOR, TICK_COLOR = "#e0e0e0", "#8a8a8a"

    keys = [k for k, _, _ in data]
    theta_j = [2 * math.pi * math.log2(j) for _, j, _ in data]
    theta_e = [2 * math.pi * math.log2(e) for _, _, e in data]
    cents = [1200 * math.log2(j / e) for _, j, e in data]

    fig = plt.figure(figsize=(11, 10))
    ax = fig.add_subplot(projection="polar")
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_ylim(0, 1.3)
    ax.set_yticks([])
    ax.spines["polar"].set_visible(False)
    ax.grid(False)                      # draw our own semitone spokes instead

    # Ghost lines: a solid spoke every 100 cents (the equal-tempered semitones) and a
    # dashed one every 50 cents, all running out to the ruler.
    for c in range(0, 1200, 50):
        t = 2 * math.pi * c / 1200
        major = c % 100 == 0
        ax.plot([t, t], [0, R_RULER], color=GRID if major else MINOR_COLOR, lw=1,
                ls="-" if major else (0, (3, 3)), zorder=0)

    # Cents ruler (angular axis): a ring with a tick every 10 cents, longer at 50 and 100.
    ring = [2 * math.pi * i / 360 for i in range(361)]   # angles for drawing full circles
    ax.plot(ring, [R_RULER] * len(ring), color=TICK_COLOR, lw=1, zorder=1)
    for c in range(0, 1200, 10):
        t = 2 * math.pi * c / 1200
        length = 0.05 if c % 100 == 0 else 0.035 if c % 50 == 0 else 0.02
        ax.plot([t, t], [R_RULER - length, R_RULER], color=TICK_COLOR, lw=1, zorder=1)

    # Rings
    ax.plot(ring, [R_JUST] * len(ring), color="#c2c2c2", lw=1, zorder=1)
    ax.plot(ring, [R_EQ] * len(ring), color="#c2c2c2", lw=1, zorder=1)

    # Short links showing each just note's drift from its equal-tempered position.
    for tj, te in zip(theta_j[:-1], theta_e[:-1]):
        ax.plot([tj, te], [R_JUST, R_EQ], color="#9c9c9c", lw=1, zorder=2)

    ax.scatter(theta_j[:-1], [R_JUST] * 12, s=90, marker="o", color=JUST_COLOR,
               edgecolor="white", linewidth=1.5, zorder=3, label="Just scale")
    ax.scatter(theta_e[:-1], [R_EQ] * 12, s=90, marker="D", color=EQUAL_COLOR,
               edgecolor="white", linewidth=1.5, zorder=3, label="Equal temperament")

    # Interval names, cents and ratios around the rim; the octave shares the unison's spot.
    def rim_label(i):
        k, j, e = data[i]
        return (f"{k} · {100 * i}¢\n"
                f"just {FRACS[i]} = {j + 1e-9:.4f}\n"
                f"equal {e:.5f}")


    labels = [
        "P1 / P8 · 0 / 1200¢\n"
        "just 1/1 = 1.0000 · 2/1 = 2.0000\n"
        "equal 1.00000 · 2.00000"
    ] + [rim_label(i) for i in range(1, 12)]
    ax.set_xticks(theta_e[:-1])
    ax.set_xticklabels(labels, fontsize=10, color=INK)
    ax.tick_params(axis="x", pad=10)

    # Cents offset of just vs equal, just outside the outer ring.
    for tj, c in zip(theta_j[1:-1], cents[1:-1]):
        ax.text(tj, R_JUST + 0.075, f"{c:+.0f}¢", ha="center", va="center",
                fontsize=8.5, color=INK_2)

    ax.set_title("Intervals on the octave circle: just vs equal temperament\n"
                 "angle = 360° × log₂(ratio), one octave = one full turn\n"
                 "ruler: tick every 10¢, longer at 50¢ and 100¢; radius only separates the two series",
                 fontsize=13, color=INK, pad=30)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=2, frameon=False,
              fontsize=11, labelcolor=INK)

    if args.show:
        fig.tight_layout()
    finish(fig, args)


if __name__ == "__main__":
    main()
