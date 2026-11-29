#!/usr/bin/env python3
"""Where does an interval's roughness come from? Harmonic by harmonic, register by register.

A real note is a stack of harmonics: the note itself (1st harmonic) plus quieter copies
at 2x, 3x, 4x ... its frequency. When two notes sound together, a harmonic of one is
rough against a harmonic of the other when the two share one of the ear's channels (see
helpers/hearing.py). The higher the harmonic, the further apart in Hz the two notes' copies
are, so a pair too close to be rough at the fundamentals can be right at the roughest
spacing a few harmonics up.

For one interval (a minor second by default) played at several pitches, the chart is a
grid: one row per pitch, one small strip per harmonic. Every strip uses the same scale,
how many ERBs (auditory filter widths) apart two harmonics are, shaded with the four
zones from helpers/hearing.py (slow beats, rough, fading, separate bands), as they fall
at that pair's pitch: the zone edges are Hz differences, so they sit at a different
number of ERBs in each strip. The dot marks where the upper
note's nearest harmonic lands, measured from the base note's harmonic: in the pink
zone, the two share a channel and sound rough. Dot colour is the pair's roughness and dot
size its strength (harmonic n at 1/n; a pair is as loud as its quieter harmonic, which
is also how it is weighted in the total, following Sethares). Read down a column to compare one harmonic
across registers, along a row to see the harmonics spread apart. Low down they move
right with each harmonic, into the rough zone; up high the filters widen about as
fast as the gaps, so the pairs stay in the rough zone.

On the right, each row's total roughness split by harmonic: how much comes from pairs
whose higher harmonic is the 1st (the fundamentals), the 2nd, and so on. Low down, a
minor second's fundamentals are too close to be fully rough (they mostly wobble), so a
bigger share of its roughness comes from its upper harmonics: about 72% at A2 against
52% at A4.

The bar scale is the largest total any interval reaches from A1 to A6 under the same
settings, so bars in different intervals' charts compare directly.

--level DB weights each harmonic by how loud it sounds (ISO 226, helpers/loudness.py)
with each note's fundamental at DB dB SPL, instead of by 1/n. The ear is much less
sensitive low down, so low pairs count for less: the fundamentals' share shrinks, most
in the low rows. The file name gets the level (..._minor_second_70db.png) and the bar
scale is recomputed under the same weighting, so compare loudness-weighted charts with
each other, not with unweighted ones.

See the limitations in helpers/hearing.py.

Run with --help for the options. Requires matplotlib.
"""
import argparse

from helpers.chart_style import (GRID, INK, INK_2, SEPARATION_AXIS_MAX, ZONE_FILL,
                                 rough_cmap, shade_zones, tidy_axes)
from helpers.cli import (add_output_args, finish,
                         interval_key, pyplot)
from helpers.hearing import (ROUGHNESS_UNIT, harmonic_pairs, nearest_pairs,
                             roughness, total_roughness, zones_at)
from helpers.interval_data import BASE_HZ, HARMONICS, INTERVAL_KEYS, INTERVALS, INTERVALS_BY_KEY
from helpers.loudness import DEFAULT_LEVEL
from helpers.notes import note_name, ordinal

DEFAULT_INTERVAL = "m2"
X_MAX = SEPARATION_AXIS_MAX
SCALE_PITCHES = [55 * 2 ** (k / 12) for k in range(61)]


def reference_scale(n, level=None):
    """The bar scale: the largest total roughness any interval reaches from A1 to A6 with
    n harmonics, in either tuning, under the same weighting (level). Totals are shown
    unscaled, in ROUGHNESS_UNIT, and every interval's chart uses this same scale, so
    charts for different intervals compare directly. Totals beyond it (e.g. -r below A1)
    widen it."""
    return max(total_roughness(f, f * ratio, n, level=level) for iv in INTERVALS[1:]
               for ratio in (float(iv.just), iv.equal) for f in SCALE_PITCHES) * 1.02


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=("Chart where an interval's roughness comes from, harmonic by harmonic, "
                     "at several pitches."),
        epilog=(
            "examples:\n"
            "  python3 -m generators.plot_harmonics                       # minor second, A2 to A5\n"
            "  python3 -m generators.plot_harmonics m3                    # minor third\n"
            "  python3 -m generators.plot_harmonics M3                    # major third\n"
            "  python3 -m generators.plot_harmonics m3 -r 55 110 220      # lower registers\n"
            "  python3 -m generators.plot_harmonics --equal               # equal temperament\n"
            "  python3 -m generators.plot_harmonics --level 70            # weighted by loudness\n"
            "  python3 -m generators.plot_harmonics --show\n"
            "\n"
            "The interval goes first, before options like -r that take several values.\n"
            "Without -o, the file is named after the interval, e.g.\n"
            "plots/harmonic_roughness_minor_third.png."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("interval", nargs="?", type=interval_key, metavar="INTERVAL",
                        help=f"interval to show, one of {', '.join(INTERVAL_KEYS)}. "
                             "Case-sensitive: m = minor, M = major, P = perfect, "
                             f"TT = tritone (default: {DEFAULT_INTERVAL})")
    parser.add_argument("-i", "--interval", dest="interval_option", type=interval_key,
                        metavar="KEY", help="the same as INTERVAL, given as an option")
    parser.add_argument("-r", "--registers", type=float, nargs="+", metavar="HZ",
                        default=[BASE_HZ / 2, BASE_HZ, BASE_HZ * 2, BASE_HZ * 4],
                        help="base-note frequencies, one row each (default: %(default)s)")
    parser.add_argument("-n", "--harmonics", type=int, default=HARMONICS, metavar="N",
                        help="harmonics per note, 1 to 12 (default: %(default)s)")
    parser.add_argument("--equal", action="store_true",
                        help="use the equal-tempered ratio instead of the just one")
    parser.add_argument("--level", type=float, nargs="?", const=DEFAULT_LEVEL, metavar="DB",
                        help="weight each harmonic by how loud it sounds (ISO 226), with each "
                             "note's fundamental at DB dB SPL, 40 to 90 (--level alone: "
                             f"{DEFAULT_LEVEL}); without it, harmonic n counts 1/n")
    add_output_args(parser, "harmonic_roughness_<interval name>.png")
    args = parser.parse_args(argv)
    if args.interval and args.interval_option and args.interval != args.interval_option:
        parser.error(f"two different intervals given: {args.interval} and "
                     f"{args.interval_option}")
    args.interval = args.interval or args.interval_option or DEFAULT_INTERVAL
    # Name the file after the interval (see Interval.slug for why not the key).
    loud = "" if args.level is None else f"_{args.level:g}db"
    args.filename = f"harmonic_roughness_{INTERVALS_BY_KEY[args.interval].slug}{loud}.png"
    if args.level is not None and not 40 <= args.level <= 90:
        parser.error("--level must be between 40 and 90 dB")
    if not 1 <= args.harmonics <= 12:
        parser.error("--harmonics must be between 1 and 12")
    if not all(20 <= f <= 4000 for f in args.registers):
        parser.error("--registers must be between 20 and 4000 Hz")
    return args


def register_row(base, ratio, n, level=None):
    """One row of the chart: the interval with its base note at `base` Hz (harmonics
    weighted by loudness at `level` dB SPL when given)."""
    pairs = harmonic_pairs(base, base * ratio, n, level)
    by_harmonic = [sum(p.contribution for p in pairs if max(p.i, p.j) == k)
                   for k in range(1, n + 1)]
    return {"base": base, "by_harmonic": by_harmonic, "total": sum(by_harmonic),
            "nearest": nearest_pairs(base, base * ratio, n, anchor="base", level=level)}


def main(argv=None):
    args = parse_args(argv)
    plt = pyplot(args)
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    ROUGH = rough_cmap()
    iv = INTERVALS_BY_KEY[args.interval]
    name, just = iv.name, iv.just
    ratio = iv.equal if args.equal else float(just)
    n = args.harmonics
    tuning = "equal temperament" if args.equal else f"just intonation, {just}"
    rows = [register_row(base, ratio, n, args.level) for base in args.registers]

    TOTAL_SCALE = reference_scale(n, args.level)
    SCALE_WIDENED = max(r["total"] for r in rows) > TOTAL_SCALE
    scale = max(TOTAL_SCALE, max(r["total"] for r in rows))
    HARM_COLORS = [ROUGH(0.15 + 0.85 * k / max(n - 1, 1)) for k in range(n)]

    ROW_H, HEAD_H, FOOT_H = 1.35, 2.45, 1.35
    fig_h = ROW_H * len(rows) + HEAD_H + FOOT_H
    fig = plt.figure(figsize=(15, fig_h))
    outer = fig.add_gridspec(len(rows), 2, width_ratios=[3.6, 1], hspace=0.5, wspace=0.06,
                             left=0.1, right=0.97, top=1 - HEAD_H / fig_h, bottom=FOOT_H / fig_h)

    for row_i, r in enumerate(rows):
        base = r["base"]
        strips = outer[row_i, 0].subgridspec(1, n, wspace=0.08)
        for i in range(1, n + 1):
            ax = fig.add_subplot(strips[0, i - 1])
            pair = r["nearest"][i - 1]
            # Zones for this pair's own pitch (the model keys zones to the lower tone).
            shade_zones(ax, zones_at(min(pair.i * pair.f1, pair.j * pair.f2)))
            j, bands, hz, strength = pair.j, pair.bands, pair.hz_apart, pair.strength
            if pair.locked:
                ax.scatter([0.03], [0.5], s=30 + 170 * strength, facecolor="white",
                           edgecolor=INK, lw=1.2, zorder=3, clip_on=False)
                ax.text(0.12, 0.5, "locked: same\nfrequency", fontsize=7.5, color=INK,
                        va="center")
            else:
                x = min(bands, X_MAX * 0.97)
                ax.scatter([x], [0.5], s=30 + 170 * strength, color=ROUGH(pair.roughness),
                           edgecolor=INK, lw=0.6, zorder=3, clip_on=False)
                ax.text(x, 0.12, f"{bands:.2f}" + ("›" if bands > X_MAX else ""),
                        ha="center", va="center", fontsize=8, color=INK)
            low_note, high_note = note_name(i * pair.f1), note_name(j * pair.f2)
            notes = low_note if pair.locked else f"{low_note} vs {high_note}"
            ax.text(0.5, 0.9, notes, transform=ax.transAxes, ha="center", va="center",
                    fontsize=8, color=INK)
            partner = "" if j == i else f" (upper's {ordinal(j)})"
            ax.text(0.5, 0.73, f"{hz:.0f} Hz apart{partner}", transform=ax.transAxes,
                    ha="center", va="center", fontsize=7.5, color=INK_2)
            ax.set_xlim(0, X_MAX)
            ax.set_ylim(0, 1)
            ax.set_yticks([])
            tidy_axes(ax)
            ax.set_xticks(range(int(X_MAX) + 1))
            ax.tick_params(labelsize=7.5, labelbottom=row_i == len(rows) - 1)
            if row_i == 0:
                ax.set_title("base note's\n" + ("1st harmonic (itself)" if i == 1
                                                  else f"{ordinal(i)} harmonic"),
                             fontsize=9.5, color=INK, pad=6)
            if i == 1:
                ax.text(-0.06, 0.62, f"{name}\non {note_name(base)}", transform=ax.transAxes,
                        ha="right", va="center", fontsize=11, color=INK)
                ax.text(-0.06, 0.18, f"{base:g} Hz", transform=ax.transAxes, ha="right",
                        va="center", fontsize=8.5, color=INK_2)

        axr = fig.add_subplot(outer[row_i, 1])
        left = 0
        for k, c in enumerate(r["by_harmonic"]):
            w = c / scale
            axr.barh(0, w, left=left, height=0.5, color=HARM_COLORS[k], edgecolor="white",
                     lw=1)
            if w > 0.07:
                axr.text(left + w / 2, 0, f"{k + 1}", ha="center", va="center", fontsize=8,
                         color="white" if k >= n / 2 else INK)
            left += w
        axr.text(left + 0.02, 0, f"{r['total']:.2f}", va="center", fontsize=9,
                 color=INK)
        fund_share = r["by_harmonic"][0] / r["total"] if r["total"] else 0
        axr.text(0, -0.5, f"{fund_share:.0%} from the fundamentals", fontsize=8.5,
                 color=INK_2, va="top")
        axr.set_xlim(0, 1.25)
        axr.set_ylim(-1, 0.8)
        axr.axis("off")
        if row_i == 0:
            axr.set_title("Total roughness, by harmonic\n" + ROUGHNESS_UNIT.replace(" at ", "\nat ")
                          + ("\n(bar scale widened to fit)" if SCALE_WIDENED else ""), loc="left",
                          fontsize=9.5, color=INK, pad=6)

    fig.text(0.1, 0.12 / fig_h,
             "Each strip: how far apart the base note's harmonic and the upper note's nearest "
             "harmonic are, in ERBs (auditory filter widths); the upper harmonic is named when it "
             "isn't the same number. Same scale in every strip.\nNote names are the nearest "
             "equal-tempered notes to each harmonic (base note's first). The bars count every pair of "
             "harmonics, not only the nearest ones shown.\n"
             + ("Model limits (helpers/hearing.py): loudness is ignored, so low notes count as "
                "loud as high ones; below about 125 Hz the roughness curve is extrapolated."
                if args.level is None else
                f"Weighted by loudness: each harmonic counted by how loud it sounds (ISO 226), "
                f"fundamentals at {args.level:g} dB SPL. Below about 125 Hz the roughness "
                "curve is extrapolated."),
             fontsize=9.5, color=INK_2, va="bottom", linespacing=1.4)
    weighting = "" if args.level is None else f", loudness-weighted at {args.level:g} dB"
    fig.suptitle(f"Harmonic roughness: {name} ({tuning}), {n} harmonics per note{weighting}",
                 fontsize=15, color=INK, y=1 - 0.3 / fig_h)
    fig.text(0.5, 1 - 0.75 / fig_h,
             "A harmonic of one note is rough against a harmonic of the other when they share a "
             "channel of the ear. Each strip measures one pair in ERBs (filter widths), so pink "
             "means\nthe pair shares a channel and sounds rough. Higher harmonics are further "
             "apart in Hz, but filters also widen at high pitches, so where each pair lands "
             "depends on the register.",
             ha="center", va="top", fontsize=10.5, color=INK_2)
    zone_handles = [Patch(facecolor=ZONE_FILL[z.name], edgecolor=GRID,
                          label=f"{z.name}: {z.heard_as}") for z in zones_at(BASE_HZ)]
    dot_handles = [
        Line2D([], [], ls="", marker="o", ms=9, color=ROUGH(0.95), mec=INK, mew=0.6,
               label="dot: where the pair lands (darker = rougher)"),
        Line2D([], [], ls="", marker="o", ms=5, color=ROUGH(0.5), mec=INK, mew=0.6,
               label="smaller dot = quieter harmonics"),
    ]
    fig.legend(handles=zone_handles + dot_handles, loc="upper center", ncol=3, frameon=False,
               fontsize=9, labelcolor=INK, bbox_to_anchor=(0.5, 1 - 1.35 / fig_h))

    finish(fig, args)


if __name__ == "__main__":
    main()
