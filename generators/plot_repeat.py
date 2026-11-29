#!/usr/bin/env python3
"""How quickly do two notes' waveforms line up again?

For each interval (base note + a note a just-intonation ratio p/q above it) this draws:
  * the base note's sine wave (blue), the upper note's sine wave (orange), and their
    sum, which is what you actually hear (black), over 8 cycles of the base note;
  * a shaded block marking one full repeating pattern. In lowest terms the ratio is
    p/q, and the sum repeats after q cycles of the base note = p cycles of the upper;
  * hollow markers at "near misses": moments before the first exact repeat when both
    waves are back within a tolerance of their starting phase (see --tolerance). Near
    misses and flips (below) are visual landmarks: they assume every note starts in
    phase, and the ear is largely deaf to the phase between separately heard notes;
  * hollow diamonds at "flipped" near misses: both waves are within the tolerance of
    half a cycle from their start, so the sum is the pattern turned upside down; and
    filled diamonds at exact flipped repeats (p and q both odd, at q/2, 3q/2, ...).
    --no-flipped turns both off;
  * the wave sum envelope: a thin grey outline the black wave swells and fades inside.
    It is |sum of e^(2 pi i r t)| over the notes (scaled), which for two notes is
    |cos(pi (p/q - 1) t)|. It always bounds the sum and touches it about once a cycle.
    It swells at every pairwise difference between the notes' frequencies: for two
    notes, f2 - f1, which is (p - q) times the common fundamental (below), so it
    equals the fundamental only when p = q + 1. It repeats with the pattern.
    Whether that swell is heard depends on the ear's auditory filters (helpers/hearing.py):
    each channel of the ear hears the sum of what falls in its band, so two notes
    close enough to share a channel make its output swell, heard as slow beats or
    roughness. The envelope is shaded by how rough the closest pair of notes is as
    pure tones at a base of BASE_HZ: darker = rougher, so the seconds and thirds are
    dark and the fifth and octave pale. Notes well apart (about two filter widths at
    A3) each have their own channel, so no single channel swells: the outline is then just geometry, not
    something you hear (any sense of a low pitch comes from the ear matching the
    notes to a harmonic series, not from this envelope). Lower BASE_HZ and more rows
    darken, because the ear's filters are wider in musical terms low down.
    The beats you hear in equal temperament come from overtones drifting, which
    pure just sine waves don't contain; those are in the slow-beat column instead.
    When p = q + 1 one envelope swell lasts exactly one repeating pattern;
  * under each interval's name, its common fundamental: the note both notes are
    harmonics of (base / q, so the base is its q-th harmonic and the upper note its
    p-th). One repeating pattern is exactly one cycle of it. It is heard as a low
    "virtual pitch" only when it is above about 30 Hz and a low harmonic (q up to
    about 6); otherwise it is greyed out. It is not always the musical root: for the
    fifth, fourth and major triad it matches, and it explains why the fourth's root
    is its upper note, but a minor triad (10:12:15) is heard as rooted on its lowest
    note, not on the fundamental two octaves and a major third below (Terhardt,
    Parncutt). Named for a base of BASE_HZ;
  * a bar chart of those two cycle counts, how far equal temperament is from the exact
    just ratio, how far its waveform has slipped out of phase at the exact repeat, and
    the slow beat that slip causes: the harmonics that line up exactly in just
    intonation (the base note's p-th and the upper note's q-th) drift by the slip
    every repeat, so they beat once every 360/slip base cycles. The rate in Hz uses
    a base note of BASE_HZ from helpers/interval_data.py.
Rows are sorted from the simplest ratio (p x q smallest) to the most complex. Chords
from CHORDS in helpers/interval_data.py follow as extra rows with three or more notes: there
the pattern repeats after D base cycles, the smallest number that makes every note's
cycle count whole (2 : 3 : 4 for a power chord), and the equal-temperament columns
report the worst note (off from just, slip) and the slowest beating pair of notes.

Run with --help for the options. Requires matplotlib.
"""
import argparse
import math
from fractions import Fraction

from helpers.chart_style import (BASE_COLOR, GRID, INK, INK_2, SHADE, THIRD_COLOR,
                                 UPPER_COLOR, note_color)
from helpers.cli import add_output_args, finish, pyplot
from helpers.interval_data import (BASE_HZ, CHORDS, DEFAULT_TOLERANCE, HARMONICS,
                                   INTERVALS, simplest_first)
from helpers.notes import note_name, ordinal
from helpers.waveforms import envelope, fundamental_heard, pattern, swell_roughness

ENV_SMOOTH, ENV_ROUGH = (0.80, 0.80, 0.80), (0.18, 0.18, 0.18)   # envelope shading range


def envelope_color(rough):
    """Grey for an envelope whose swell has roughness `rough` (0 to 1): darker = rougher."""
    return tuple(a + (b - a) * rough for a, b in zip(ENV_SMOOTH, ENV_ROUGH))
T = 8                           # time window, in cycles of the base note
N = 1200                        # samples across the window
FAINT_ABOVE = HARMONICS         # harmonics above this are too faint for their beat to matter


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=("Chart how quickly two notes' waveforms line up again, for each interval "
                     "in standard just intonation: exact repeats, near misses, and how far "
                     "equal temperament drifts from an exact repeat."),
        epilog=(
            "near misses:\n"
            "  A near miss is a moment before the first exact repeat when both waves are\n"
            "  back within TOLERANCE cycles of their starting phase. One cycle is 360\n"
            f"  degrees, so the default {DEFAULT_TOLERANCE:g} is {DEFAULT_TOLERANCE * 360:g} degrees. Raise it to mark more near\n"
            "  misses, lower it to keep only the closest ones. Mirror-image near misses\n"
            "  just before the exact repeat are left out.\n"
            "\n"
            "flipped near misses:\n"
            "  The same test, but against half a cycle from the start for both waves. There\n"
            "  the two waves are each upside down, so their sum is the pattern flipped.\n"
            "  Hollow diamonds mark these; filled diamonds mark exact flips, which happen\n"
            "  halfway through each pattern when both numbers of the ratio are odd.\n"
            "  Use --no-flipped to leave them all out.\n"
            "\n"
            "examples:\n"
            "  python3 -m generators.plot_repeat\n"
            f"  python3 -m generators.plot_repeat --tolerance {DEFAULT_TOLERANCE / 2:g}\n"
            f"  python3 -m generators.plot_repeat -t {DEFAULT_TOLERANCE * 2:g} -o loose.png\n"
            "  python3 -m generators.plot_repeat --no-flipped\n"
            "  python3 -m generators.plot_repeat --show"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("-t", "--tolerance", type=float, default=DEFAULT_TOLERANCE,
                        metavar="CYCLES",
                        help="near-miss tolerance in cycles, above 0 and at most 0.5 "
                             f"(default: %(default)s, which is {DEFAULT_TOLERANCE * 360:g} "
                             "degrees of phase)")
    parser.add_argument("--no-flipped", dest="flipped", action="store_false",
                        help="leave out flipped near misses and exact flipped repeats")
    add_output_args(parser, "waveform_repeat.png")
    args = parser.parse_args(argv)
    if not 0 < args.tolerance <= 0.5:
        parser.error("--tolerance must be greater than 0 and at most 0.5 cycles")
    return args


def build_rows(args):
    """The chart's rows: every interval (simplest first), then every chord."""
    common = dict(tolerance=args.tolerance, window=T, flipped=args.flipped,
                  base_hz=BASE_HZ, faint_above=FAINT_ABOVE)
    rows = [pattern([Fraction(1), iv.just], [1.0, iv.equal], name=iv.key, text=iv.text,
                    **common)
            for iv in simplest_first(INTERVALS[1:])]         # skip the unison (trivial)
    for chord in CHORDS:
        justs = [iv.just for iv in chord.intervals]
        q = math.lcm(*(j.denominator for j in justs))
        rows.append(pattern(justs, [iv.equal for iv in chord.intervals], name=chord.name,
                            text=":".join(str(int(j * q)) for j in justs), **common))
    return rows, len(INTERVALS) - 1


def main(argv=None):
    args = parse_args(argv)
    plt = pyplot(args)
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    rows, n_intervals = build_rows(args)

    ts = [T * i / (N - 1) for i in range(N)]

    fig = plt.figure(figsize=(13, 10.5 + 0.8 * (len(rows) - 12)))
    gs = fig.add_gridspec(len(rows), 2, width_ratios=[2.4, 1], hspace=0, wspace=0.2,
                          left=0.09, right=0.90, top=0.79 if args.flipped else 0.812,
                          bottom=0.07)

    axes = []
    for i, r in enumerate(rows):
        ax = fig.add_subplot(gs[i, 0], sharex=axes[0] if axes else None)
        axes.append(ax)
        q, ratios = r.q, r.ratios
        amp = 1 / len(ratios)            # each note's height, so the sum peaks at 1
        if i == n_intervals:             # first chord row: set it off from the intervals
            ax.spines["top"].set_visible(True)
            ax.spines["top"].set_color(INK_2)

        if q <= T:
            ax.axvspan(0, q, color=SHADE, zorder=0)                 # one full pattern
            for k in range(1, T // q + 1):
                ax.axvline(k * q, color=INK, lw=1.2 if k == 1 else 0.8,
                           ls="--" if k == 1 else ":", zorder=2)
        else:
            # The repeat falls beyond the window, so say where it is in the margin.
            ax.text(1.012, 0.45, f"repeats at\ncycle {q} →", transform=ax.transAxes,
                    ha="left", va="center", fontsize=9, color=INK_2, clip_on=False)

        waves = [[amp * math.sin(2 * math.pi * r * t) for t in ts] for r in ratios]
        for k, wave in enumerate(waves):
            ax.plot(ts, wave, color=note_color(k), lw=1,
                    alpha=0.6, zorder=3)
        ax.plot(ts, [sum(v) for v in zip(*waves)], color=INK, lw=1.6, zorder=4)
        # Wave sum envelope: the sum swells and fades inside |sum of amp * e^(2 pi i r t)|. For two
        # notes that is |cos(pi (r-1) t)|.
        env = [envelope(ratios, t) for t in ts]
        # Heard as a swell when the closest pair of notes shares one channel of the ear.
        rough = swell_roughness(ratios, BASE_HZ)
        env_style = dict(color=envelope_color(rough), lw=1 + 0.5 * rough, zorder=3.5)
        ax.plot(ts, env, **env_style)
        ax.plot(ts, [-e for e in env], **env_style)

        # Near misses: a dotted line, a hollow marker where the sum crosses zero, and the
        # combined phase error in degrees in the band above the waves.
        labels = []                     # (time, text, color), drawn together below
        for t, err in r.near:
            ax.plot([t, t], [-1.1, 1.12], color=INK_2, lw=0.9, ls=(0, (1, 2)), zorder=2)
            ax.plot([t], [0], marker="o", ms=6, mfc="white", mec=INK, mew=1.2, zorder=5)
            labels.append((t, f"{err * 360:.0f}° off", INK_2))
        # Flipped near misses: same treatment with a hollow diamond; exact flips get a filled one.
        for t, err in r.flip_near:
            ax.plot([t, t], [-1.1, 1.12], color=INK_2, lw=0.9, ls=(0, (1, 2)), zorder=2)
            ax.plot([t], [0], marker="D", ms=5.5, mfc="white", mec=INK, mew=1.2, zorder=5)
            labels.append((t, f"{err * 360:.0f}° off", INK_2))
        for t in r.flips:
            ax.plot([t, t], [-1.1, 1.12], color=INK, lw=0.9, ls="-.", zorder=2)
            ax.plot([t], [0], marker="D", ms=5.5, mfc=INK, mec=INK, mew=1.2, zorder=5)
            labels.append((t, "flipped", INK))
        # Centre each label on its line; when two lines are close, push their labels apart
        # (left one ends at its line, right one starts at its line).
        labels.sort()
        align = ["center"] * len(labels)
        for k in range(1, len(labels)):
            if labels[k][0] - labels[k - 1][0] < 0.5:
                align[k - 1], align[k] = "right", "left"
        for (t, text, color), ha in zip(labels, align):
            x = t + {"center": 0, "right": 0.03, "left": -0.03}[ha]
            ax.text(x, 1.28, text, ha=ha, va="center", fontsize=7.5, color=color, zorder=6)

        ax.set_xlim(0, T)
        ax.set_ylim(-1.1, 1.5)
        ax.set_yticks([])
        ax.set_xticks(range(T + 1))
        ax.grid(axis="x", color=GRID, lw=1)
        ax.set_axisbelow(True)
        for side in ("left", "right") if i == n_intervals else ("top", "left", "right"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(axis="x", length=0, labelbottom=False)
        root = BASE_HZ / q
        heard = fundamental_heard(BASE_HZ, q)
        ax.text(-0.012, 0.27, f"fund. {note_name(root)}, {root:.3g} Hz", transform=ax.transAxes,
                alpha=1 if heard else 0.45,
                ha="right", va="center", fontsize=8.5, color=INK_2)
        ax.text(-0.012, 0.6, f"{r.name}   {r.text}", transform=ax.transAxes,
                ha="right", va="center", fontsize=11, color=INK)

    axes[-1].tick_params(axis="x", labelbottom=True, labelsize=10, labelcolor=INK_2)
    axes[-1].set_xlabel("time, in cycles of the base note", fontsize=10, color=INK_2, labelpad=8)
    axes[-1].text(-0.13, -1.25,
                  "Common fundamental: the note every tone here is a harmonic of; one pattern is "
                  "one cycle of it. Greyed out where it is\nbelow 30 Hz or the base note is above "
                  "its 6th harmonic: then it isn't heard as a pitch. It isn't always the musical "
                  "root:\na minor triad is heard as rooted on its lowest note.",
                  transform=axes[-1].transAxes, fontsize=8, color=INK_2, va="top",
                  linespacing=1.3)
    axes[0].text(-0.012, 1.08, f"common fundamental\n(base note {note_name(BASE_HZ)}, {BASE_HZ:g} Hz)",
                 transform=axes[0].transAxes, ha="right", va="bottom", fontsize=8.5,
                 color=INK_2)
    axes[0].set_title("Sound waves, 8 cycles of the base note", loc="left", fontsize=11,
                      color=INK, pad=10)

    # Right panel: cycles of each note in one repeating pattern, plus the equal-temperament columns.
    COL_CENTS, COL_SLIP, COL_BEAT = 1.08, 1.34, 1.64
    axb = fig.add_subplot(gs[:, 1])
    for i, r in enumerate(rows):
        n = len(r.counts)
        h = 0.66 / n                                         # bar height per note
        for k, c in enumerate(r.counts):
            y = i - 0.33 + h * (k + 0.5)
            axb.barh(y, c, height=h * 0.85, color=note_color(k))
            axb.text(c + 0.7, y, str(c), va="center", fontsize=9 if n < 3 else 8, color=INK)
        axb.text(COL_CENTS, i, f"{abs(r.cents_off):.0f}¢", transform=axb.get_yaxis_transform(),
                 ha="center", va="center", fontsize=10, color=INK)
        axb.text(COL_SLIP, i, f"{r.slip_deg:.1f}°", transform=axb.get_yaxis_transform(),
                 ha="center", va="center", fontsize=10, color=INK)
        if len(r.counts) > 2 and r.pair_hz:
            axb.text(COL_BEAT, i - 0.13, " · ".join(f"{hz:.2g}" if hz < 10 else f"{hz:.0f}"
                                                     for hz in r.pair_hz) + " Hz",
                     transform=axb.get_yaxis_transform(), ha="center", va="center",
                     fontsize=10, color=INK)
            axb.text(COL_BEAT, i + 0.2, "one per pair of notes",
                     transform=axb.get_yaxis_transform(), ha="center", va="center",
                     fontsize=8.5, color=INK_2)
        elif r.beat_cycles is None:
            axb.text(COL_BEAT, i, "none", transform=axb.get_yaxis_transform(), ha="center",
                     va="center", fontsize=10, color=INK_2)
        else:
            hz = BASE_HZ / r.beat_cycles
            faint = r.beat_faint
            axb.text(COL_BEAT, i - 0.13, f"{r.beat_cycles:.0f} cycles",
                     transform=axb.get_yaxis_transform(), ha="center", va="center",
                     fontsize=10, color=INK_2 if faint else INK, alpha=0.6 if faint else 1)
            axb.text(COL_BEAT, i + 0.2, f"{hz:.2f} Hz" if hz < 10 else f"{hz:.0f} Hz",
                     transform=axb.get_yaxis_transform(), ha="center", va="center",
                     fontsize=8.5, color=INK_2, alpha=0.6 if faint else 1)
    for x, header in ((COL_CENTS, "off from\njust"), (COL_SLIP, "phase slip\nat repeat"),
                      (COL_BEAT, f"slow beat,\n{BASE_HZ:g} Hz note")):
        axb.text(x, -0.7, header, transform=axb.get_yaxis_transform(), ha="center",
                 va="bottom", fontsize=8.5, color=INK_2, clip_on=False)
    axb.text((COL_CENTS + COL_BEAT) / 2, -1.45, "equal temperament", transform=axb.get_yaxis_transform(),
             ha="center", va="bottom", fontsize=9.5, color=INK, clip_on=False)
    if n_intervals < len(rows):
        axb.axhline(n_intervals - 0.5, color=INK_2, lw=0.8, xmin=0, xmax=1)
    axb.text(COL_SLIP - 0.13, len(rows) - 0.05,
             "Slow beat: the harmonics that line up in just\n"
             "intonation (base note's p-th, upper note's q-th)\n"
             "drift by the slip each repeat. Grey: they are\n"
             f"above the {ordinal(FAINT_ABOVE)} harmonic and too faint to matter.\n"
             "Chords list each pair of notes' beat, slowest first.",
             transform=axb.get_yaxis_transform(), ha="left", va="top", fontsize=8,
             color=INK_2, clip_on=False, linespacing=1.3)
    axb.set_ylim(len(rows) - 0.5, -0.5)
    axb.set_xlim(0, 50)
    axb.set_yticks([])
    axb.set_xticks(range(0, 51, 10))
    axb.grid(axis="x", color=GRID, lw=1)
    axb.set_axisbelow(True)
    for side in ("top", "left", "right"):
        axb.spines[side].set_visible(False)
    axb.spines["bottom"].set_color(GRID)
    axb.tick_params(axis="x", length=0, labelsize=10, labelcolor=INK_2)
    axb.set_xlabel("cycles in one repeating pattern", fontsize=10, color=INK_2, labelpad=8)
    axb.set_title("Cycles until the pattern repeats", loc="left", fontsize=11, color=INK, pad=10)

    fig.suptitle("How quickly do two notes' waves line up again?", fontsize=15, color=INK,
                 y=0.975)
    fig.text(0.5, 0.94,
             "All notes start in phase. The shaded block is one full repeating pattern; "
             "rows run from the simplest ratio (top) to the most complex (bottom).",
             ha="center", fontsize=10.5, color=INK_2)
    fig.text(0.5, 0.918,
             f"Near miss: every wave back within {args.tolerance:g} cycle "
             f"({args.tolerance * 360:.0f}°) of its starting phase. Near misses and flips assume "
             "all notes start in phase: landmarks to see, not to hear.",
             ha="center", fontsize=10.5, color=INK_2)
    if args.flipped:
        fig.text(0.5, 0.896,
                 "Flipped: every wave back near half a cycle from their start, so the sum is the "
                 "pattern upside down.", ha="center", fontsize=10.5, color=INK_2)
    handles = [
        Line2D([], [], color=BASE_COLOR, lw=2, alpha=0.7, label="base note"),
        Line2D([], [], color=UPPER_COLOR, lw=2, alpha=0.7, label="upper note"),
        *([Line2D([], [], color=THIRD_COLOR, lw=2, alpha=0.7, label="third note (chords)")]
          if n_intervals < len(rows) else []),
        Line2D([], [], color=INK, lw=2, label="all together (what you hear)"),
        Line2D([], [], color=INK, lw=1.2, ls="--", label="first exact repeat"),
        Patch(facecolor=SHADE, label="one repeating pattern"),
        Line2D([], [], color=envelope_color(0.1), lw=1.1, label="wave sum envelope (swell and fade)"),
        Line2D([], [], color=envelope_color(1), lw=1.5,
               label="darker envelope = heard as rougher (closest notes share an ear channel)"),
        Line2D([], [], color=INK_2, lw=0.9, ls=(0, (1, 2)), marker="o", ms=6, mfc="white",
               mec=INK, mew=1.2, label="near miss"),
    ]
    if args.flipped:
        handles += [
            Line2D([], [], color=INK_2, lw=0.9, ls=(0, (1, 2)), marker="D", ms=5.5, mfc="white",
                   mec=INK, mew=1.2, label="flipped near miss"),
            Line2D([], [], color=INK, lw=0.9, ls="-.", marker="D", ms=5.5, mfc=INK, mec=INK,
                   mew=1.2, label="exact flipped repeat"),
        ]
    fig.legend(handles=handles, loc="upper center",
               bbox_to_anchor=(0.5, 0.878 if args.flipped else 0.9), ncol=(len(handles) + 1) // 2,
               frameon=False, fontsize=9.5, labelcolor=INK)

    finish(fig, args)


if __name__ == "__main__":
    main()
