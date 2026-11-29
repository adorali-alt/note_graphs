#!/usr/bin/env python3
"""A power chord on three guitar strings: why 2 : 3 : 4, and what's shared between them.

A power chord in its common shape on the low E string (root on the low E string, the
fifth and the octave two frets higher on the A and D strings) puts three notes in the
ratio 2 : 3 : 4. Those numbers are harmonic numbers of a note an octave below the root,
which no string plays: for E5 (E2, B2, E3) it's E1, 41.2 Hz. Each string plays one
harmonic of that unplayed note, and each string's own overtones land on further
harmonics of it:
  * root string (harmonic 2):  E1's harmonics 2, 4, 6, 8 ...  (all the even ones)
  * fifth string (harmonic 3): E1's harmonics 3, 6, 9, 12 ...
  * octave string (harmonic 4): E1's harmonics 4, 8, 12 ...
So a string's whole sound is never one mode of another string, but the strings' series
overlap: the octave string's whole series sits on the root string's even modes, and the
fifth string meets the root string at every 6th harmonic of E1 (its 2nd = the root's 3rd).
Every frequency in the chord belongs to E1's series, which is why it fuses so well.

The animation draws:
  * top: the three strings, nut on the left, bridge on the right, each the sum of its
    modes after the same pick stroke near the bridge. The fretted strings vibrate on a
    shorter length, so their loops are different lengths even where frequencies match:
    what lines up is frequency over time, not shape along the string. The dials turn
    once per cycle of each string: 2, 3 and 4 turns for E1's one;
  * middle: the harmonic ladder: E1's harmonic series across, each string's harmonics
    as dots on it (bigger = stronger, for this pick position), and shading where two or
    three strings share a frequency;
  * bottom: each string's movement at a pickup near the bridge over one cycle of E1,
    and their sum. The strings finish 2, 3 and 4 cycles and are all back in step at
    the end: the chord's combined wave repeats once per cycle of E1. The GIF loops there.

By default the fifth is tuned pure (3/2), as in the harmonic series. A guitar is
equal-tempered, with the fifth about 2 cents flat: --equal shows that, and the ladder
gives how far apart the "shared" harmonics then are, and how slowly they beat.

Model limits: ideal, undamped, perfectly flexible strings (real strings are slightly
stiff, so their high modes run a little sharp); every string plucked to the same height
at the same spot; the pickup shows displacement at one point. Hugely slowed down: one
cycle of E1 takes 24 ms.

Run with --help for the options. Requires matplotlib.
"""
import argparse
import math

import numpy as np

from helpers.chart_style import GRID, INK, INK_2, SHADE, note_color, tidy_axes
from helpers.cli import add_output_args, finish_animation, output_path, pyplot
from helpers.interval_data import INTERVALS_BY_KEY
from helpers.notes import note_name, ordinal
from helpers.strings import LOW_E_HZ, displacement, pluck_amplitudes, triangle

DEFAULT_MODES = 8
DEFAULT_PICK = 0.15          # pick distance from the bridge, as a fraction of the open string
PICKUP = 0.08                # pickup distance from the bridge, same units
LADDER_MAX = 12              # harmonics of the unplayed note shown on the ladder
SILENT = 1e-9
POINTS = 400
TRACE_POINTS = 800


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=("Animate a power chord on three guitar strings (2 : 3 : 4), and show "
                     "which harmonics the strings share."),
        epilog=(
            "examples:\n"
            "  python3 -m generators.plot_power_chord              # E5, open low E string\n"
            "  python3 -m generators.plot_power_chord --fret 5     # A5, root at the 5th fret\n"
            "  python3 -m generators.plot_power_chord --equal      # equal-tempered fifth\n"
            "  python3 -m generators.plot_power_chord --show\n"
            "\n"
            "The GIF loops after one cycle of the unplayed note an octave below the root."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--fret", type=int, default=0, metavar="N",
                        help="fret of the root on the low E string, 0 (open) to 12; the "
                             "fifth and octave are two frets higher on the A and D strings "
                             "(default: %(default)s, an E5 chord)")
    parser.add_argument("--equal", action="store_true",
                        help="tune the fifth in equal temperament, as a guitar is, instead "
                             "of pure 3/2")
    parser.add_argument("-n", "--modes", type=int, default=DEFAULT_MODES, metavar="N",
                        help="modes added up per string, 1 to 16 (default: %(default)s)")
    parser.add_argument("-p", "--pick", type=float, default=DEFAULT_PICK, metavar="FRACTION",
                        help="where the strings are picked, as a distance from the bridge in "
                             "fractions of the open string's length, 0.05 to 0.4 "
                             "(default: %(default)s)")
    parser.add_argument("--frames", type=int, default=144, metavar="N",
                        help="frames per cycle of the unplayed note, 48 to 400 "
                             "(default: %(default)s)")
    parser.add_argument("--fps", type=int, default=24,
                        help="frames per second in the GIF (default: %(default)s)")
    add_output_args(parser, "power_chord_strings.gif")
    args = parser.parse_args(argv)
    if not 0 <= args.fret <= 12:
        parser.error("--fret must be between 0 and 12")
    if not 1 <= args.modes <= 16:
        parser.error("--modes must be between 1 and 16")
    if not 0.05 <= args.pick <= 0.4:
        parser.error("--pick must be between 0.05 and 0.4")
    if not 48 <= args.frames <= 400:
        parser.error("--frames must be between 48 and 400")
    if not 1 <= args.fps <= 60:
        parser.error("--fps must be between 1 and 60")
    if not args.show and output_path(args).suffix.lower() != ".gif":
        parser.error("the output must be a .gif file")
    return args


def pitch_class(hz):
    """'E2' -> 'E': the note name without its octave number."""
    return note_name(hz).rstrip("-0123456789")


def build_strings(args):
    """The three strings: name, fret, frequency, vibrating length (as a fraction of the
    open string, for drawing), harmonic number of the unplayed note, and the modes the
    pick stroke excites."""
    fifth = INTERVALS_BY_KEY["P5"]
    root = LOW_E_HZ * 2 ** (args.fret / 12)
    ratios = [1, fifth.equal if args.equal else float(fifth.just), 2]
    names = ["low E string", "A string", "D string"]
    frets = [args.fret, args.fret + 2, args.fret + 2]
    strings = []
    for s, (name, fret, ratio) in enumerate(zip(names, frets, ratios)):
        length = 2 ** (-fret / 12)
        pick_at = 1 - args.pick / length          # fraction along this string, from the fret end
        strings.append({
            "name": name, "fret": fret, "hz": root * ratio, "length": length,
            "number": 2 * ratio,                   # harmonic of the unplayed note (2, 3, 4)
            "pick_at": pick_at, "pickup_at": 1 - PICKUP / length,
            "amps": pluck_amplitudes(pick_at, args.modes), "color": note_color(s),
        })
    return root, strings


def main(argv=None):
    args = parse_args(argv)
    plt = pyplot(args)
    from matplotlib.animation import FuncAnimation
    from matplotlib.patches import Circle

    root, strings = build_strings(args)
    f0 = root / 2                                   # the unplayed note
    chord = f"{pitch_class(root)}5"
    low = note_name(f0)
    tuning = "equal-tempered fifth" if args.equal else "pure fifth (3/2)"

    STR_H, LADDER_H, LANE_H, SUM_H, HEAD_H, FOOT_H = 0.85, 2.5, 0.55, 0.85, 1.35, 1.2
    blocks = [3 * STR_H + 0.4, LADDER_H, 3 * LANE_H + SUM_H + 0.3]
    fig_h = sum(blocks) + HEAD_H + FOOT_H + 1.2
    fig = plt.figure(figsize=(12, fig_h), facecolor="white")
    outer = fig.add_gridspec(3, 1, height_ratios=blocks, hspace=0.4, left=0.22,
                             right=0.97, top=1 - HEAD_H / fig_h, bottom=FOOT_H / fig_h)
    g_str = outer[0].subgridspec(3, 2, width_ratios=[9, 1], hspace=0.3, wspace=0.04)
    g_trace = outer[2].subgridspec(4, 2, width_ratios=[9, 1],
                                   height_ratios=[LANE_H] * 3 + [SUM_H], hspace=0.15,
                                   wspace=0.04)

    def dial(ax, colour):
        ax.add_patch(Circle((0, 0), 1, facecolor="white", edgecolor=GRID, lw=1))
        ax.plot([0], [0], "o", ms=2.5, color=INK)
        ax.set_xlim(-1.25, 1.25)
        ax.set_ylim(-1.25, 1.25)
        ax.set_aspect("equal")
        ax.axis("off")
        hand, = ax.plot([0, 0], [0, 0.85], color=colour, lw=1.8, solid_capstyle="round")
        return hand

    def hand_at(hand, turns):
        angle = 2 * math.pi * turns
        hand.set_data([0, 0.85 * math.sin(angle)], [0, 0.85 * math.cos(angle)])

    # --- The strings, nut (left) to bridge (right). ---
    u = np.linspace(0, 1, POINTS)                   # position along each vibrating length
    lines, hands = [], []
    for s, st in enumerate(strings):
        ax = fig.add_subplot(g_str[s, 0])
        start = 1 - st["length"]                    # where the vibrating part begins
        X = start + u * st["length"]
        ax.set_xlim(-0.01, 1.01)
        ax.set_ylim(-1.3, 1.3)
        ax.axis("off")
        ax.plot([0, start], [0, 0], color=GRID, lw=2)         # behind the fret: still
        ax.plot([0], [0], "s", ms=5, color=INK)                 # nut
        ax.plot([1], [0], "s", ms=5, color=INK)                 # bridge
        if st["fret"]:
            ax.plot([start, start], [-0.35, 0.35], color=INK_2, lw=2)
            ax.text(start, -0.5, f"fret {st['fret']}", ha="center", va="top", fontsize=7.5,
                    color=INK_2)
        ax.plot(X, triangle(st["pick_at"], u), ls="--", lw=0.9, color=INK_2)
        line, = ax.plot(X, displacement(st["amps"], u, 0), color=st["color"], lw=2.4)
        where = "open" if st["fret"] == 0 else f"fret {st['fret']}"
        ax.text(-0.03, 0.66, f"{st['name']}, {where}: {note_name(st['hz'])}",
                transform=ax.transAxes, ha="right", va="center", fontsize=10.5, color=INK)
        number = st["number"]
        num_text = f"{number:g}" if abs(number - round(number)) < 1e-9 else f"{number:.4f}"
        ax.text(-0.03, 0.26, f"{st['hz']:.1f} Hz = {num_text} × {low}",
                transform=ax.transAxes, ha="right", va="center", fontsize=8.5, color=INK_2)
        lines.append(line)
        hands.append(dial(fig.add_subplot(g_str[s, 1]), st["color"]))
        if s == 0:
            ax.text(0, 1.25, "nut", ha="center", fontsize=8, color=INK_2)
            ax.text(1, 1.25, "bridge", ha="center", fontsize=8, color=INK_2)
            ax.text(1 - args.pick, 1.25, "pick", ha="center", fontsize=8, color=INK_2)

    # --- The harmonic ladder: every string's harmonics on the unplayed note's series. ---
    axl = fig.add_subplot(outer[1])
    rows_y = {"low": 3.0, 0: 2.0, 1: 1.0, 2: 0.0}
    axl.set_xlim(0.4, LADDER_MAX + 0.6)
    axl.set_ylim(-0.6, 4.0)
    tidy_axes(axl)
    axl.set_yticks([])
    columns = {}                       # harmonic number -> [(string, its harmonic, Hz)]
    for s, st in enumerate(strings):
        top = abs(st["amps"][0])
        j = 1
        while j * st["number"] <= LADDER_MAX + 0.3:
            k = j * st["number"]
            columns.setdefault(round(k), []).append((s, j, j * st["hz"]))
            amp = abs(st["amps"][j - 1]) if j <= args.modes else 0
            mute = amp < SILENT * top
            size = 18 + 230 * (amp / top) ** 0.7
            axl.scatter([k], [rows_y[s]], s=size, zorder=3,
                        facecolor="white" if mute else st["color"],
                        edgecolor=st["color"], lw=1.2)
            axl.text(k, rows_y[s] - 0.42, ordinal(j), ha="center", va="center",
                     fontsize=7, color=INK_2)
            j += 1
        axl.axhline(rows_y[s], color=st["color"], lw=0.6, alpha=0.35, zorder=1)
        axl.text(0.25, rows_y[s], f"{st['name']} ({note_name(st['hz'])})",
                 ha="right", va="center", fontsize=9.5, color=st["color"])
    for k in range(1, LADDER_MAX + 1):
        axl.scatter([k], [rows_y["low"]], s=22, facecolor="white" if k == 1 else GRID,
                    edgecolor=INK_2, lw=0.8, zorder=3)
    axl.axhline(rows_y["low"], color=GRID, lw=0.6, zorder=1)
    axl.text(0.25, rows_y["low"], f"{low}'s harmonic series\n({low} itself: no string)",
             ha="right", va="center", fontsize=9.5, color=INK_2, linespacing=1.2)
    for k, members in sorted(columns.items()):
        if len(members) < 2:
            continue
        axl.axvspan(k - 0.38, k + 0.38, color=SHADE, alpha=0.6, lw=0, zorder=0)
        label = "all 3" if len(members) == 3 else "2 share"
        spread = max(m[2] for m in members) - min(m[2] for m in members)
        if spread > 1e-6:
            label += f"\n{spread:.2f} Hz off:\nbeats every {1 / spread:.1f} s"
        axl.text(k, 3.55, label, ha="center", va="center", fontsize=7.5, color=INK,
                 linespacing=1.15)
    axl.set_xticks(range(1, LADDER_MAX + 1),
                   [f"{k}\n{note_name(k * f0)}\n{k * f0:.0f} Hz" for k in
                    range(1, LADDER_MAX + 1)])
    axl.tick_params(labelsize=8)
    axl.set_title(f"Every frequency in the chord is a harmonic of {low} ({f0:.1f} Hz), "
                  "which no string plays.\nDots: each string's harmonics, bigger = "
                  "stronger. Shaded: frequencies two or three strings share.",
                  fontsize=10, color=INK, loc="left", pad=8, linespacing=1.4)

    # --- One cycle of the unplayed note, at a pickup near the bridge. ---
    T = np.linspace(0, 1, TRACE_POINTS)             # time, in cycles of the unplayed note
    traces = [np.array([displacement(st["amps"], st["pickup_at"], st["number"] * t)
                        for t in T]) for st in strings]
    traces.append(sum(traces))
    labels = [f"{st['name']}\n{st['number']:.4g} cycles" for st in strings] + \
             ["all three added:\nwhat the pickup hears"]
    colours = [st["color"] for st in strings] + [INK]
    revealed, cursors = [], []
    for lane, (y, label, colour) in enumerate(zip(traces, labels, colours)):
        ax = fig.add_subplot(g_trace[lane, 0])
        lim = np.abs(y).max() * 1.2 or 1
        ax.set_xlim(0, 1)
        ax.set_ylim(-lim, lim)
        ax.axhline(0, color=GRID, lw=0.6)
        ax.plot(T, y, color=colour, lw=1, alpha=0.2)
        bold, = ax.plot([], [], color=colour, lw=1.8 if lane < 3 else 2.2)
        cycles = round(strings[lane]["number"]) if lane < 3 else 1
        for c in range(1, cycles + 1):
            ax.axvline(c / strings[lane]["number"] if lane < 3 else 1, color=colour,
                       lw=0.8, ls=":", alpha=0.7)
        cursors.append(ax.axvline(0, color=INK_2, lw=0.8))
        revealed.append(bold)
        ax.set_yticks([])
        tidy_axes(ax)
        ax.spines["bottom"].set_visible(lane == 3)
        ax.tick_params(labelbottom=lane == 3, labelsize=8.5)
        ax.text(-0.03, 0.5, label, transform=ax.transAxes, ha="right", va="center",
                fontsize=9 if lane < 3 else 10, color=colour, linespacing=1.2)
        if lane == 0:
            ax.set_title(f"At a pickup near the bridge, over one cycle of {low}: the strings "
                         "do 2, 3 and 4 cycles (dotted lines), and all are back in step at "
                         "the end", fontsize=10, color=INK, loc="left", pad=8)
        if lane == 3:
            ax.set_xlabel(f"time, in cycles of {low} ({1000 / f0:.0f} ms each)", fontsize=9.5,
                          color=INK_2)
            low_hand = dial(fig.add_subplot(g_trace[lane, 1]), INK)
            fig.axes[-1].text(0, -1.45, f"{low}: 1 turn", ha="center", va="top",
                              fontsize=8, color=INK_2)

    ratio_text = " : ".join(f"{st['number']:.4g}" for st in strings)
    fig.suptitle(f"Power chord {chord} on three strings: {ratio_text} ({tuning})",
                 fontsize=15, color=INK, y=1 - 0.3 / fig_h)
    fig.text(0.5, 1 - 0.7 / fig_h,
             f"2 : 3 : 4 are harmonic numbers of {low}, an octave below the lowest string. "
             "Each string plays one of them, and its own overtones land on more of them,\n"
             "so the strings share frequencies, though no string's whole sound equals one "
             "mode of another. The dials turn once per cycle of each string.",
             ha="center", va="top", fontsize=10, color=INK_2, linespacing=1.4)
    fig.text(0.22, 0.12 / fig_h,
             "Ideal, undamped strings, all plucked to the same height at the same spot; "
             f"each string shows its first {args.modes} modes added.\nThe fretted strings "
             "vibrate on a shorter length, so their loops differ in length even where "
             "frequencies match.\nHugely slowed down: one cycle of "
             f"{low} takes {1000 / f0:.0f} ms."
             + (" The equal-tempered fifth is 2 cents flat, so the strings drift very "
                "slowly out of step." if args.equal else ""),
             fontsize=8.5, color=INK_2, va="bottom", linespacing=1.4)

    def draw(frame):
        t = frame / args.frames
        for st, line, hand in zip(strings, lines, hands):
            line.set_ydata(displacement(st["amps"], u, st["number"] * t))
            hand_at(hand, st["number"] * t)
        hand_at(low_hand, t)
        cut = int(t * (TRACE_POINTS - 1)) + 1
        for y, bold, cursor in zip(traces, revealed, cursors):
            bold.set_data(T[:cut], y[:cut])
            cursor.set_xdata([t, t])
        return []

    draw(0)
    anim = FuncAnimation(fig, draw, frames=args.frames, interval=1000 / args.fps)
    finish_animation(anim, fig, args, args.fps)


if __name__ == "__main__":
    main()
