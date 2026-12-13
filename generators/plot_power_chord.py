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

--third adds the next harmonic, 5: the major third, an octave and a third above the root,
on the G string one fret above the root's fret (G♯3 for E5). That makes 2 : 3 : 4 : 5, a
major chord (the open E major shape's low four strings). The third's harmonics land on
5, 10, 15 ...: its own fundamental is shared with no string, its 2nd meets the root
string's 5th and its 3rd meets the fifth string's 5th, so it's tied in more loosely
than the fifth and octave are.

--minor adds the minor third instead, on the open G string for E (G3; the open E minor
shape's low four strings): E2 : B2 : E3 : G3 = 10 : 15 : 20 : 24. Now the unplayed note
everything is a harmonic of is ten times lower than the root, not two: C-1, 8.2 Hz, far
below hearing (a minor chord's common fundamental is a major third below its root, as
the waveform repeat chart notes). So the strings' series meet far less often: the third's
harmonics meet the root string's only at the 120th harmonic of C-1 (its 5th, the root's
12th), and the whole pattern repeats only every 10 cycles of the root, not every 2. The
GIF is longer to match.

--chord picks other shapes, all rooted on the low E string (for E, with --fret 0):
  * minor-add-b9: E2, B2, F3, G3, a minor chord with a flat ninth (F) for its third's
    neighbour: the semitone rub of much black metal. 30 : 45 : 64 : 72.
  * diminished: E2, B♭2, E3, G3, the 5-limit diminished triad 45 : 54 : 64 (its fifth
    64/45, 610 cents) spread over four strings: 45 : 64 : 90 : 108.
  * diminished-7th: the same plus C♯4 on the B string (the open Edim7 shape), taking
    the diminished seventh as 5/3, its enharmonic major sixth: 45 : 64 : 90 : 108 : 150.
Their patterns repeat only after 30 or 45 cycles of the root, too long to loop. For any
chord whose pattern is over MAX_LOOP_STEP root cycles, the GIF shows two cycles of the
root (one cycle of the note an octave below it) and the strings jump at the loop because
they aren't back in step; the ladder measures against that lower note's harmonics, and
shades the pairs of harmonics close enough to beat or sound rough (from the hearing
model) instead of the ones that coincide.

The animation draws:
  * top: the strings, nut on the left, bridge on the right, each the sum of its modes
    after the same pick stroke near the bridge. The fretted strings vibrate on a
    shorter length, so their loops are different lengths even where frequencies match:
    what lines up is frequency over time, not shape along the string. The dials turn
    once per cycle of each string: 2, 3, 4 (and 5) turns for E1's one;
  * middle: the harmonic ladder: E1's harmonic series across, each string's harmonics
    as dots on it (bigger = stronger, for this pick position), and shading where
    strings share a frequency. When a "shared" pair isn't exactly together (--equal),
    the column says how far apart it is and how the ear hears that, from the hearing
    model in helpers/hearing.py (slow beats, rough, fading, separate). The title gives
    the chord's roughness between the strings, from the same model and on the same
    scale as the harmonic roughness charts;
  * bottom: each string's movement at a pickup near the bridge over one cycle of E1,
    and their sum. The strings finish whole numbers of cycles and are all back in step
    at the end: the chord's combined wave repeats once per cycle of E1. The GIF loops
    there.

By default the strings are tuned pure, as in the harmonic series. A guitar is
equal-tempered: the fifth is about 2 cents flat and the major third about 14 cents
sharp. --equal shows that.

Model limits: ideal, undamped, perfectly flexible strings (real strings are slightly
stiff, so their high modes run a little sharp); every string plucked to the same height
at the same spot; the pickup shows displacement at one point. The roughness figures use
the hearing model's own assumptions (harmonic n at strength 1/n, the curve extrapolated
below about 125 Hz), not the plucked strings' strengths; the loudness-weighted figure
also counts each harmonic by how loud it sounds at --level dB SPL (ISO 226). Hugely
slowed down: one cycle of E1 takes 24 ms.

Run with --help for the options. Requires matplotlib.
"""
import argparse
import math
from fractions import Fraction

import numpy as np

from helpers.chart_style import GRID, INK, INK_2, SHADE, note_color, tidy_axes
from helpers.cli import add_output_args, finish_animation, output_path, pyplot
from helpers.hearing import LOW_MODELS, MEASURED_FROM_HZ, chord_roughness, zone_of
from helpers.interval_data import HARMONICS
from helpers.loudness import DEFAULT_LEVEL
from helpers.notes import note_name, ordinal, uses_sharps
from helpers.strings import LOW_E_HZ, displacement, pluck_amplitudes, triangle

DEFAULT_MODES = 8
DEFAULT_PICK = 0.15          # pick distance from the bridge, as a fraction of the open string
PICKUP = 0.08                # pickup distance from the bridge, same units
SILENT = 1e-9
ROUGH_PAIR, BEAT_PAIR = "#e34948", "#9a9a9a"   # lines joining close harmonics
LOCKED_HZ = 1e-6
POINTS = 400
TRACE_POINTS = 800

# Open strings, in semitones above the low E string.
OPEN_STRINGS = {"low E string": 0, "A string": 5, "D string": 10, "G string": 15,
                "B string": 19}
# Each chord: its title (after the root's name), file name, and strings, lowest first:
# which string, semitones above the root (for the fret and equal temperament), and the
# pure ratio to the root.
POWER = [("low E string", 0, "1"), ("A string", 7, "3/2"), ("D string", 12, "2")]
DIMINISHED = [("low E string", 0, "1"), ("A string", 6, "64/45"), ("D string", 12, "2"),
              ("G string", 15, "12/5")]
CHORDS = {
    "power": ("5", "power_chord_strings.gif", POWER),
    "major": (" major", "major_chord_strings.gif", POWER + [("G string", 16, "5/2")]),
    "minor": (" minor", "minor_chord_strings.gif", POWER + [("G string", 15, "12/5")]),
    "minor-add-b9": ("m(add♭9)", "minor_add_flat9_chord_strings.gif",
                     [("low E string", 0, "1"), ("A string", 7, "3/2"),
                      ("D string", 13, "32/15"), ("G string", 15, "12/5")]),
    "diminished": (" diminished", "diminished_chord_strings.gif", DIMINISHED),
    "diminished-7th": (" diminished 7th", "diminished_7th_chord_strings.gif",
                       DIMINISHED + [("B string", 21, "10/3")]),
}
MAX_LOOP_STEP = 10           # longer patterns than this many root cycles aren't looped
WINDOW_STEP = 2              # instead: show one cycle of the note an octave below the root
DEFAULT_FRAMES = 144
MINOR_FRAMES = 360           # the minor chord's loop is 5 times longer: more frames


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=("Animate a power chord on three guitar strings (2 : 3 : 4), or "
                     "another chord with --chord (--third: major, 2 : 3 : 4 : 5; --minor: "
                     "minor, 10 : 15 : 20 : 24), and show which harmonics the strings "
                     "share."),
        epilog=(
            "examples:\n"
            "  python3 -m generators.plot_power_chord              # E5, open low E string\n"
            "  python3 -m generators.plot_power_chord --third      # E major: add G♯ on the G string\n"
            "  python3 -m generators.plot_power_chord --minor      # E minor: add G, the open G string\n"
            "  python3 -m generators.plot_power_chord --chord diminished-7th\n"
            "  python3 -m generators.plot_power_chord --fret 5     # A5, root at the 5th fret\n"
            "  python3 -m generators.plot_power_chord --equal      # equal temperament, as on a guitar\n"
            "  python3 -m generators.plot_power_chord --third --equal\n"
            "  python3 -m generators.plot_power_chord --show\n"
            "\n"
            "The GIF loops after one cycle of the unplayed note: an octave below the\n"
            "root, or with --minor ten times lower. Chords whose pattern is longer\n"
            f"than {MAX_LOOP_STEP} cycles of the root show two cycles of the root instead.\n"
            "Without -o the file is named after the chord, e.g. minor_chord_strings.gif."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--fret", type=int, default=0, metavar="N",
                        help="fret of the root on the low E string, 0 (open) to 12; the "
                             "fifth and octave are two frets higher on the A and D strings "
                             "(default: %(default)s, an E5 chord)")
    parser.add_argument("--chord", choices=list(CHORDS), default="power",
                        help="which chord (default: %(default)s)")
    parser.add_argument("--third", action="store_true",
                        help="the same as --chord major: add the major third (harmonic 5) "
                             "on the G string, one fret above the root's, 2 : 3 : 4 : 5")
    parser.add_argument("--minor", action="store_true",
                        help="the same as --chord minor: add the minor third (an octave up) "
                             "on the G string, at the root's fret, 10 : 15 : 20 : 24")
    parser.add_argument("--equal", action="store_true",
                        help="tune in equal temperament, as a guitar is, instead of pure "
                             "ratios")
    parser.add_argument("--level", type=float, default=DEFAULT_LEVEL, metavar="DB",
                        help="playback level, dB SPL of each string's fundamental, for the "
                             "loudness-weighted roughness, 40 to 90 (default: %(default)g)")
    parser.add_argument("-n", "--modes", type=int, default=DEFAULT_MODES, metavar="N",
                        help="modes added up per string, 1 to 16 (default: %(default)s)")
    parser.add_argument("-p", "--pick", type=float, default=DEFAULT_PICK, metavar="FRACTION",
                        help="where the strings are picked, as a distance from the bridge in "
                             "fractions of the open string's length, 0.05 to 0.4 "
                             "(default: %(default)s)")
    parser.add_argument("--frames", type=int, metavar="N",
                        help="frames per cycle of the unplayed note, 48 to 800 "
                             f"(default: {DEFAULT_FRAMES}, or {MINOR_FRAMES} with --minor)")
    parser.add_argument("--fps", type=int, default=24,
                        help="frames per second in the GIF (default: %(default)s)")
    add_output_args(parser, "power_chord_strings.gif")
    args = parser.parse_args(argv)
    shortcuts = [c for c, flag in (("major", args.third), ("minor", args.minor)) if flag]
    if len(shortcuts) + (args.chord != "power") > 1:
        parser.error("choose one chord: --third, --minor or --chord")
    if shortcuts:
        args.chord = shortcuts[0]
    args.third, args.minor = args.chord == "major", args.chord == "minor"
    args.filename = CHORDS[args.chord][1]
    if args.frames is None:
        args.frames = MINOR_FRAMES if args.minor else DEFAULT_FRAMES
    if not 0 <= args.fret <= 12:
        parser.error("--fret must be between 0 and 12")
    if not 40 <= args.level <= 90:
        parser.error("--level must be between 40 and 90 dB")
    if not 1 <= args.modes <= 16:
        parser.error("--modes must be between 1 and 16")
    if not 0.05 <= args.pick <= 0.4:
        parser.error("--pick must be between 0.05 and 0.4")
    if not 48 <= args.frames <= 800:
        parser.error("--frames must be between 48 and 800")
    if not 1 <= args.fps <= 60:
        parser.error("--fps must be between 1 and 60")
    if not args.show and output_path(args).suffix.lower() != ".gif":
        parser.error("the output must be a .gif file")
    return args


def harmonic_step(layout):
    """How many times lower than the root the note every string is a harmonic of is:
    the smallest whole number that makes every string's pure ratio to the root a whole
    multiple of 1/step. The pure pattern repeats once every `step` cycles of the root.

    >>> [harmonic_step(CHORDS[c][2]) for c in CHORDS]
    [2, 2, 10, 30, 45, 45]
    """
    return math.lcm(*(Fraction(ratio).denominator for _, _, ratio in layout))


def chord_step(args):
    """(the pure pattern's length in root cycles, the step the animation uses): the
    same, unless the pattern is too long to loop, when the animation shows WINDOW_STEP
    cycles of the root."""
    step = harmonic_step(CHORDS[args.chord][2])
    return step, (step if step <= MAX_LOOP_STEP else WINDOW_STEP)


def build_strings(args):
    """The strings: name, fret, frequency, vibrating length (as a fraction of the open
    string, for drawing), harmonic number of the unplayed note, and the modes the pick
    stroke excites.

    >>> root, strings = build_strings(parse_args(["--third"]))
    >>> [round(st["number"], 6) for st in strings], [st["fret"] for st in strings]
    ([2.0, 3.0, 4.0, 5.0], [0, 2, 2, 1])
    >>> root, strings = build_strings(parse_args(["--minor"]))
    >>> [round(st["number"], 6) for st in strings], [st["fret"] for st in strings]
    ([10.0, 15.0, 20.0, 24.0], [0, 2, 2, 0])
    >>> root, strings = build_strings(parse_args(["--chord", "diminished-7th"]))
    >>> [round(st["number"], 4) for st in strings], [st["fret"] for st in strings]
    ([2.0, 2.8444, 4.0, 4.8, 6.6667], [0, 1, 2, 0, 2])
    """
    root = LOW_E_HZ * 2 ** (args.fret / 12)
    layout = CHORDS[args.chord][2]
    step = chord_step(args)[1]
    strings = []
    for s, (name, semitones, just) in enumerate(layout):
        fret = args.fret + semitones - OPEN_STRINGS[name]
        ratio = 2 ** (semitones / 12) if args.equal else float(Fraction(just))
        length = 2 ** (-fret / 12)
        pick_at = 1 - args.pick / length          # fraction along this string, from the fret end
        strings.append({
            "name": name, "fret": fret, "hz": root * ratio, "length": length,
            "cents": 1200 * math.log2(2 ** (semitones / 12) / float(Fraction(just))),
            "number": step * ratio,
            "pick_at": pick_at, "pickup_at": 1 - PICKUP / length,
            "amps": pluck_amplitudes(pick_at, args.modes), "color": note_color(s),
        })
    return root, strings


def roughness_figures(freqs, level):
    """The chord's roughness between its notes (helpers/hearing.py, HARMONICS harmonics
    per note): the standard figure, its range over the ways of extrapolating below
    MEASURED_FROM_HZ, the figure with each harmonic weighted by its loudness at `level`
    dB SPL (ISO 226), and the number of note pairs.

    >>> from helpers.strings import LOW_E_HZ
    >>> fig = roughness_figures([LOW_E_HZ * r for r in (1, 1.5, 2)], 70)
    >>> [round(fig[k], 2) for k in ("standard", "low", "high", "loudness")], fig["pairs"]
    ([3.92, 3.81, 3.97, 3.0], 3)
    """
    totals = [chord_roughness(freqs, HARMONICS, low=m)[0] for m in LOW_MODELS]
    loud, pairs = chord_roughness(freqs, HARMONICS, level=level)
    return {"standard": totals[0], "low": min(totals), "high": max(totals),
            "loudness": loud, "pairs": pairs}


def describe_gap(spread, f_low):
    """How a 'shared' pair of harmonics that isn't exactly together is heard: how far
    apart, the hearing model's zone for it (helpers/hearing.py), and the beat rate.

    >>> print(describe_gap(0.28, 247.0))
    0.28 Hz off
    slow beats,
    every 3.6 s
    >>> print(describe_gap(3.27, 412.0))
    3.27 Hz off
    slow beats,
    3.3 a second
    """
    zone = zone_of(f_low, f_low + spread)
    rate = f"every {1 / spread:.1f} s" if spread < 1 else f"{spread:.1f} a second"
    return f"{spread:.2f} Hz off\n{zone.name},\n{rate}"


def main(argv=None):
    args = parse_args(argv)
    plt = pyplot(args)
    from matplotlib.animation import FuncAnimation
    from matplotlib.patches import Circle

    root, strings = build_strings(args)
    n_str = len(strings)
    # Diminished chords are spelled with flats (E, G, B♭, D♭), whatever the key.
    sharps = uses_sharps(root) and not args.chord.startswith("diminished")

    def name(hz):
        return note_name(hz, sharps)

    pattern_step, step = chord_step(args)
    window = pattern_step != step            # the pattern is too long: show a window of it
    whole_numbers = [round(st["number"]) for st in strings]
    pure_numbers = [round(pattern_step * float(Fraction(just)))
                    for _, _, just in CHORDS[args.chord][2]]
    unplayed_hz = root / step
    low = name(unplayed_hz)
    pattern_low = name(root / pattern_step)
    pitch = name(root).rstrip("-0123456789")
    chord = pitch + CHORDS[args.chord][0]
    tuning = "equal temperament" if args.equal else "pure ratios"
    ladder_max = 15 if args.third else 60 if args.minor else 16 if window else 12
    # A long ladder labels only the columns some string plays on.
    sparse = ladder_max > 16
    below = ("an octave below the lowest string" if step == 2 else
             f"{step} times lower than the lowest string, far below hearing")
    counts = ", ".join(map(str, whole_numbers[:-1])) + f" and {whole_numbers[-1]}"
    words = {3: "three", 4: "four", 5: "five"}[n_str]
    dotted = max(whole_numbers) <= 8          # cycle lines on the traces, when few enough

    STR_H, LADDER_H, LANE_H, SUM_H, HEAD_H, FOOT_H = 0.85, 2.3 + 0.3 * n_str, 0.55, 0.85, 1.35, 2.0
    if step != 2 or window:
        HEAD_H += 0.25                  # the subtitle needs a third line
    blocks = [n_str * STR_H + 0.4, LADDER_H, n_str * LANE_H + SUM_H + 0.3]
    fig_h = sum(blocks) + HEAD_H + FOOT_H + 1.2
    fig = plt.figure(figsize=(12, fig_h), facecolor="white")
    outer = fig.add_gridspec(3, 1, height_ratios=blocks, hspace=0.55, left=0.22,
                             right=0.97, top=1 - HEAD_H / fig_h, bottom=FOOT_H / fig_h)
    g_str = outer[0].subgridspec(n_str, 2, width_ratios=[9, 1], hspace=0.3, wspace=0.04)
    g_trace = outer[2].subgridspec(n_str + 1, 2, width_ratios=[9, 1],
                                   height_ratios=[LANE_H] * n_str + [SUM_H], hspace=0.15,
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

    u = np.linspace(0, 1, POINTS)
    lines, hands = [], []
    for s, st in enumerate(strings):
        ax = fig.add_subplot(g_str[s, 0])
        start = 1 - st["length"]
        X = start + u * st["length"]
        ax.set_xlim(-0.01, 1.01)
        ax.set_ylim(-1.3, 1.3)
        ax.axis("off")
        ax.plot([0, start], [0, 0], color=GRID, lw=2)
        ax.plot([0], [0], "s", ms=5, color=INK)
        ax.plot([1], [0], "s", ms=5, color=INK)
        if st["fret"]:
            ax.plot([start, start], [-0.35, 0.35], color=INK_2, lw=2)
            ax.text(start, -0.5, f"fret {st['fret']}", ha="center", va="top", fontsize=7.5,
                    color=INK_2)
        ax.plot(X, triangle(st["pick_at"], u), ls="--", lw=0.9, color=INK_2)
        line, = ax.plot(X, displacement(st["amps"], u, 0), color=st["color"], lw=2.4)
        where = "open" if st["fret"] == 0 else f"fret {st['fret']}"
        ax.text(-0.03, 0.66, f"{st['name']}, {where}: {name(st['hz'])}",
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

    axl = fig.add_subplot(outer[1])
    rows_y = {s: n_str - 1 - s for s in range(n_str)}
    rows_y["low"] = n_str
    label_y = n_str + 0.75
    axl.set_xlim(0.4, ladder_max + 0.6)
    axl.set_ylim(-0.6, n_str + 1.3)
    tidy_axes(axl)
    axl.set_yticks([])
    columns = {}
    for s, st in enumerate(strings):
        top = abs(st["amps"][0])
        j = 1
        while j * st["number"] <= ladder_max + 0.3:
            k = j * st["number"]
            columns.setdefault(round(k), []).append((s, j, j * st["hz"]))
            amp = abs(st["amps"][j - 1]) if j <= args.modes else 0
            mute = amp < SILENT * top
            size = (18 + 230 * (amp / top) ** 0.7) * (0.6 if sparse else 1)
            axl.scatter([k], [rows_y[s]], s=size, zorder=3,
                        facecolor="white" if mute else st["color"],
                        edgecolor=st["color"], lw=1.2)
            axl.text(k, rows_y[s] - 0.42, ordinal(j), ha="center", va="center",
                     fontsize=6 if sparse else 7, color=INK_2)
            j += 1
        axl.axhline(rows_y[s], color=st["color"], lw=0.6, alpha=0.35, zorder=1)
        axl.text(0.25, rows_y[s], f"{st['name']} ({name(st['hz'])})",
                 ha="right", va="center", fontsize=9.5, color=st["color"])
    for k in range(1, ladder_max + 1):
        axl.scatter([k], [rows_y["low"]], s=8 if sparse else 22,
                    facecolor="white" if k == 1 else GRID, edgecolor=INK_2,
                    lw=0.5 if sparse else 0.8, zorder=3)
    axl.axhline(rows_y["low"], color=GRID, lw=0.6, zorder=1)
    axl.text(0.25, rows_y["low"], f"{low}'s harmonic series\n"
             + ("(for reference)" if window else f"({low} itself: no string)"),
             ha="right", va="center", fontsize=9.5, color=INK_2, linespacing=1.2)
    close_pairs = {"slow beats": 0, "rough": 0}
    if window:
        # Nothing coincides: instead join each pair of harmonics from different strings
        # close enough to share an ear channel (the hearing model's slow-beat and rough
        # zones), coloured by zone. Too many to label one by one.
        everything = sorted((j * st["number"], s, j * st["hz"])
                            for s, st in enumerate(strings)
                            for j in range(1, int((ladder_max + 0.3) / st["number"]) + 1))
        shared = {}
        for i, (k1, s1, f1) in enumerate(everything):
            for k2, s2, f2 in everything[i + 1:]:
                zone = zone_of(f1, f2)
                if not zone.fluctuates:
                    break
                if s1 == s2:
                    continue
                if abs(f2 - f1) <= LOCKED_HZ:        # exactly together (an octave): shaded
                    shared.setdefault(round(k1, 6), {(s1, f1)}).add((s2, f2))
                    continue
                close_pairs[zone.name] += 1
                axl.plot([k1, k2], [rows_y[s1], rows_y[s2]], zorder=2, lw=2.2, alpha=0.75,
                         color=ROUGH_PAIR if zone.name == "rough" else BEAT_PAIR,
                         solid_capstyle="round")
        columns = {k: [(s, 0, f) for s, f in members] for k, members in shared.items()}
    for k, members in sorted(columns.items()):
        if len(members) < 2:
            continue
        width = 0.8 if sparse else 0.38
        axl.axvspan(k - width, k + width, color=SHADE, alpha=0.6, lw=0, zorder=0)
        label = f"all {n_str}" if len(members) == n_str else f"{len(members)} share"
        spread = max(m[2] for m in members) - min(m[2] for m in members)
        if spread > LOCKED_HZ:
            label += "\n" + describe_gap(spread, min(m[2] for m in members))
        axl.text(k, label_y, label, ha="center", va="center", fontsize=7.5, color=INK,
                 linespacing=1.15)
    ticks = ([1] + sorted(k for k in columns if k <= ladder_max) if sparse
             else range(1, ladder_max + 1))
    axl.set_xticks(ticks, [f"{k}\n{name(k * unplayed_hz)}"
                           + ("" if sparse else f"\n{k * unplayed_hz:.0f} Hz") for k in ticks])
    axl.tick_params(labelsize=7 if sparse else 8)

    other = build_strings(argparse.Namespace(**{**vars(args), "equal": not args.equal}))[1]
    pure_strings, equal_strings = (other, strings) if args.equal else (strings, other)

    def rough_line(count, label):
        p, e = (roughness_figures([st["hz"] for st in group[:count]], args.level)
                for group in (pure_strings, equal_strings))
        n = p["pairs"]
        return (f"{label} ({n} pairs): pure {p['standard']:.2f} ({p['low']:.2f}–"
                f"{p['high']:.2f}), equal {e['standard']:.2f} ({e['low']:.2f}–"
                f"{e['high']:.2f});  per pair {p['standard'] / n:.2f} / "
                f"{e['standard'] / n:.2f};" + ("\n" if window else "  ")
                + f"loudness-weighted at {args.level:g} dB: "
                f"{p['loudness']:.2f} / {e['loudness']:.2f}")
    rough = rough_line(n_str, chord)
    if args.minor:
        meet = math.lcm(whole_numbers[0], whole_numbers[-1])
        rough = (f"The {strings[-1]['name']} meets the others only at harmonic {meet} "
                 f"({name(meet * unplayed_hz)}: its {ordinal(meet // whole_numbers[-1])}, "
                 f"the {strings[0]['name']}'s {ordinal(meet // whole_numbers[0])}), off "
                 "this ladder.\n" + rough)
    if args.third or args.minor:
        rough = rough_line(3, f"{pitch}5") + "\n" + rough
    axl.set_title((f"Pure, every frequency is a harmonic of {pattern_low} "
                   f"({root / pattern_step:.2f} Hz), {pattern_step} times below the root, so "
                   f"few coincide. The ladder measures against {low}'s.\nDots: each string's "
                   "harmonics, bigger = stronger. Shaded: frequencies strings share exactly.\n"
                   "Lines: harmonics of different strings close enough to share an ear "
                   f"channel without coinciding, {close_pairs['rough']} rough (red) and "
                   f"{close_pairs['slow beats']} beating slowly (grey).\n" if window else
                   f"Every frequency in the chord is a harmonic of {low} ({unplayed_hz:.1f} Hz), "
                   "which no string plays.\nDots: each string's harmonics, bigger = "
                   "stronger. Shaded: frequencies strings share; how far apart, and how "
                   "the ear hears it, when not exact.\n")
                  + "Roughness between the strings (hearing model, on the harmonic "
                  "roughness charts' scale). In brackets: the range over\nthree ways of "
                  f"extrapolating below {MEASURED_FROM_HZ} Hz, where nothing was measured. "
                  "Pairs shown pure / equal-tempered.\n" + rough,
                  fontsize=9.5, color=INK, loc="left", pad=8, linespacing=1.45)

    T = np.linspace(0, 1, TRACE_POINTS)
    traces = [np.array([displacement(st["amps"], st["pickup_at"], st["number"] * t)
                        for t in T]) for st in strings]
    traces.append(sum(traces))
    labels = [f"{st['name']}\n{st['number']:.4g} cycles" for st in strings] + \
             [f"all {words} added:\nwhat the pickup hears"]
    colours = [st["color"] for st in strings] + [INK]
    revealed, cursors = [], []
    for lane, (y, label, colour) in enumerate(zip(traces, labels, colours)):
        is_sum = lane == n_str
        ax = fig.add_subplot(g_trace[lane, 0])
        lim = np.abs(y).max() * 1.2 or 1
        ax.set_xlim(0, 1)
        ax.set_ylim(-lim, lim)
        ax.axhline(0, color=GRID, lw=0.6)
        ax.plot(T, y, color=colour, lw=1, alpha=0.2)
        bold, = ax.plot([], [], color=colour, lw=2.2 if is_sum else 1.8)
        number = 1 if is_sum else strings[lane]["number"]
        for c in range(1, round(number) + 1 if dotted or is_sum else 0):
            ax.axvline(c / number, color=colour, lw=0.8, ls=":", alpha=0.7)
        cursors.append(ax.axvline(0, color=INK_2, lw=0.8))
        revealed.append(bold)
        ax.set_yticks([])
        tidy_axes(ax)
        ax.spines["bottom"].set_visible(is_sum)
        ax.tick_params(labelbottom=is_sum, labelsize=8.5)
        ax.text(-0.03, 0.5, label, transform=ax.transAxes, ha="right", va="center",
                fontsize=10 if is_sum else 9, color=colour, linespacing=1.2)
        if lane == 0:
            cycles = ", ".join(f"{st['number']:.3g}" for st in strings[:-1])
            ax.set_title(
                (f"At a pickup near the bridge, over one cycle of {low} (two of the root): "
                 f"the strings do {cycles} and {strings[-1]['number']:.3g} cycles,\nso "
                 f"they are not back in step; pure, that takes {pattern_step} cycles of the "
                 f"root ({1000 * pattern_step / root:.0f} ms). The GIF jumps at the loop.")
                if window else
                (f"At a pickup near the bridge, over one cycle of {low}: the strings "
                 f"do {counts} cycles{' (dotted lines)' if dotted else ''},\n"
                 "and all are back in step at "
                 "the end" + (" (nearly, in equal temperament)" if args.equal else "")),
                fontsize=10, color=INK, loc="left", pad=8, linespacing=1.35)
        if is_sum:
            ax.set_xlabel(f"time, in cycles of {low} ({1000 / unplayed_hz:.0f} ms each)", fontsize=9.5,
                          color=INK_2)
            low_hand = dial(fig.add_subplot(g_trace[lane, 1]), INK)
            fig.axes[-1].text(0, -1.45, f"{low}: 1 turn", ha="center", va="top",
                              fontsize=8, color=INK_2)

    ratio_text = (" : ".join(map(str, pure_numbers)) if window else
                  " : ".join(f"{st['number']:.4g}" for st in strings))
    kind = "Power chord " if args.chord == "power" else ""
    fig.suptitle(f"{kind}{chord} on {words} strings: {ratio_text} ({tuning})",
                 fontsize=15, color=INK, y=1 - 0.3 / fig_h)
    whole = " : ".join(map(str, whole_numbers))
    fig.text(0.5, 1 - 0.7 / fig_h,
             (f"Pure, {ratio_text} are harmonic numbers of {pattern_low} "
              f"({root / pattern_step:.2f} Hz), {pattern_step} times below the lowest string, so "
              f"the strings' pattern repeats only every {pattern_step} cycles of the root.\n"
              "Few of their harmonics coincide; the ones that nearly do beat against each "
              "other. Too long to loop: the GIF shows two cycles of the root,\nand the "
              "strings jump when it starts again. The dials turn once per cycle of each string."
              if window else
              f"{whole} are harmonic numbers of {low}, {below}. "
              "Each string plays one of them, and its own overtones land on more of them,\n"
              "so the strings share frequencies, though no string's whole sound equals one "
              "mode of another. The dials turn once per cycle of each string."
              if step == 2 else
              f"{whole} are harmonic numbers of {low} ({unplayed_hz:.1f} Hz), {below}.\n"
              "Each string plays one of them and its own overtones land on more of them, so "
              "the strings share frequencies,\nthough far fewer than in a major chord. "
              "The dials turn once per cycle of each string."),
             ha="center", va="top", fontsize=10, color=INK_2, linespacing=1.4)
    drift = ""
    if args.equal:
        offsets = [f"the {st['name']} {abs(st['cents']):.0f} cents "
                   f"{'sharp' if st['cents'] > 0 else 'flat'}"
                   for st in strings if abs(st["cents"]) > 0.5]
        drift = ("\nEqual temperament puts " + ", ".join(offsets)
                 + " of pure, so the strings drift slowly out of step.")
    fig.text(0.22, 0.12 / fig_h,
             "Ideal, undamped strings, all plucked to the same height at the same spot; "
             f"each string shows its first {args.modes} modes added.\nThe fretted strings "
             "vibrate on a shorter length, so their loops differ in length even where "
             "frequencies match.\nHugely slowed down: one cycle of "
             f"{low} takes {1000 / unplayed_hz:.0f} ms." + drift
             + f"\nRoughness: helpers/hearing.py, {HARMONICS} harmonics per note at 1/n, "
             "not these plucks' strengths. Below "
             f"{MEASURED_FROM_HZ} Hz it's extrapolated;\nthe bracketed range is how much "
             "the way of extrapolating matters. Loudness-weighted: each harmonic counted by "
             "how loud it sounds\n(ISO 226:2003), with the fundamentals at "
             f"{args.level:g} dB SPL. More strings make more pairs, so compare chords "
             "per pair.",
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
