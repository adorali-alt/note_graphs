#!/usr/bin/env python3
"""Why do some intervals sound rough? The ear's auditory filters, and how they change.

The inner ear sorts sound into overlapping frequency channels (auditory filters). Two
pure tones inside the same channel move the same patch of the ear, so you hear one tone
that swells and fades (beating). How that sounds depends on how far apart the two tones
are:
  * under about 15 swells a second: slow beats, a wobble or throb you can count;
  * faster, and close: roughness, the harsh, buzzy, dissonant sound. For two pure tones
    it is roughest about 18 Hz apart at A1, 22 Hz at A3 and 34 Hz at A5 (Plomp and
    Levelt's measurements, as fitted by Sethares);
  * further apart, roughness fades, and once the tones are in separate channels you
    hear two clean notes.
Filter width is Glasberg and Moore's ERB: about 31 Hz at A1, 48 Hz at A3, widening to
roughly 11% of the frequency higher up. In musical terms the filters are wide at the
bottom (about a fifth at A1) and narrow to about two semitones from the middle of the
piano upwards, which is why close intervals sound muddy low down and clean high up.
Separations are shown in ERBs (one filter width).

Real notes also have harmonics (2x, 3x ... the note's frequency), and every harmonic of
one note can be rough against every harmonic of the other. This chart draws:
  * top left: how rough two pure tones sound against their separation in ERBs, for
    the chosen base note (with A1 and A5 for comparison: the peak moves with pitch),
    and the zones for the base note;
  * top right: which intervals are rough at each pitch: the zones redrawn with pitch
    across and interval (in semitones) up, so you can read up from a note. The zone
    edges are the main lines; one ERB is a thin reference line, and the dashed line
    is the roughest interval at each pitch;
  * middle: the same intervals played at different pitches: each interval's total
    roughness (just intonation) as its base note moves from A1 to A6. Low down the
    filters are wide in musical terms, so seconds, thirds and fourths all turn rough
    (the "muddy" low register), and even fifths roughen below about A2. Below about
    125 Hz the roughness curve is extrapolated beyond Plomp and Levelt's data, and
    loudness is ignored, so the bottom octave is the least certain part. Higher up
    the wider intervals clean up, but a minor second stays rough in every register. (Very low, a minor second is too close even
    for roughness: its pure tones just beat slowly, a muddy wobble.);
  * bottom: for every interval at the chosen base note, where each close pair of
    harmonics falls on the separation scale (ERBs), in just intonation and equal
    temperament, ringed when the pair is rough at its own pitch (zone edges sit at
    fewer ERBs for higher harmonics, so one shading for the row would mislead),
    the interval's total roughness, and how many harmonic pairs land exactly on each
    other ("locked": no beating at all).
Rows are sorted from the simplest ratio (p x q smallest) to the most complex, like the
waveform repeat chart. The hearing model (ERB, roughness, zones) is in helpers/hearing.py.

--level DB weights each harmonic by how loud it sounds (ISO 226, helpers/loudness.py),
with each note's fundamental at DB dB SPL, instead of by 1/n, and saves beating_<DB>db.png.
The ear is much less sensitive low down, so the middle panel changes most: thirds,
fourths and fifths still get rougher going down, but level off below about A2 instead of
climbing, and the minor second is roughest in the middle of the range, not at the
bottom. Louder playback (say 85 dB) moves the curves back towards the unweighted ones.
The top panels (two equally loud pure tones) are the same either way.

Run with --help for the options. Requires matplotlib.
"""
import argparse
import math
import textwrap

from helpers.chart_style import (EQUAL_COLOR, GRID, INK, INK_2, JUST_COLOR, ROUGH_FILL,
                                 SEPARATION_AXIS_MAX, ZONE_FILL, shade_zones, tidy_axes)
from helpers.hearing import (COINCIDENT_HZ, MEASURED_FROM_HZ, ROUGHNESS_UNIT, band_separation, erb,
                             hz_for_bands, nearest_pairs, roughest_hz, roughness,
                             total_roughness, zone_of, zones_at)
from helpers.cli import add_output_args, finish, pyplot
from helpers.loudness import DEFAULT_LEVEL
from helpers.interval_data import (BASE_HZ, HARMONICS, INTERVALS, INTERVALS_BY_KEY,
                                   simplest_first)
from helpers.notes import note_name

REGISTER_LINES = [("m2", "#e34948"), ("M2", "#eb6834"), ("m3", "#eda100"),
                  ("M3", "#2a78d6"), ("P4", "#e87ba4"), ("P5", "#008300")]
X_MAX = SEPARATION_AXIS_MAX
PITCH_MIN, PITCH_MAX = 55, 1760


def close_pairs(f1, f2, n, level=None):
    """[(ERBs apart, loudness, Hz apart, rough?)] pairing each harmonic of the upper note
    (f2) with the nearest harmonic of the base note (f1); a pair is as loud as its
    quieter harmonic. rough? is whether the pair is in the rough zone at its own pitch
    (zone edges sit at fewer ERBs for higher harmonics). Pairs more than half the base
    frequency apart have no near neighbour and are left out."""
    return [(pr.bands, pr.strength, pr.hz_apart,
             zone_of(pr.i * pr.f1, pr.j * pr.f2).name == "rough")
            for pr in nearest_pairs(f1, f2, n, anchor="upper", level=level)
            if pr.hz_apart <= f1 / 2 + COINCIDENT_HZ]


def octave_axis(ax, lo, hi):
    ax.set_xscale("log")
    ax.set_xlim(lo, hi)
    ticks = [lo * 2 ** k for k in range(round(math.log2(hi / lo)) + 1)]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{note_name(f)}\n{f:g} Hz" for f in ticks])
    ax.minorticks_off()


def semitones_above(f, hz):
    """The interval, in semitones, from f up to f + hz."""
    return 12 * math.log2(1 + hz / f)


BAND_Y_MIN, BAND_Y_MAX = 0.3, 26                               # semitones shown


def zone_edge(f, hz):
    """A zone boundary (a Hz difference above a note at f), in semitones, clamped to
    the panel."""
    return min(max(semitones_above(f, hz) if hz != math.inf else BAND_Y_MAX, BAND_Y_MIN),
               BAND_Y_MAX)


def spread_apart(ys, gap, floor):
    """Label heights for lines ending at sorted heights ys: neighbours closer than `gap`
    are pushed apart symmetrically until none overlap, and none sits below `floor`.

    >>> spread_apart([1.0, 1.0, 5.0], gap=1, floor=0)
    [0.5, 1.5, 5.0]
    """
    ys = list(ys)
    for _ in range(300):
        for k in range(1, len(ys)):
            overlap = gap - (ys[k] - ys[k - 1])
            if overlap > 0:
                ys[k - 1] -= overlap / 2
                ys[k] += overlap / 2
        ys[0] = max(ys[0], floor)
    return ys


def size(loud):
    return max(10, 90 * min(loud, 1.2))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=("Chart why intervals sound rough, using the ear's auditory filters: "
                     "how roughness depends on separation, how it changes with pitch, how "
                     "each interval's roughness changes with register, and where each "
                     "interval's harmonics fall, in just intonation and equal temperament."),
        epilog=(
            "how pairs are chosen:\n"
            "  Each note gets N partials, its harmonics: the note itself (the 1st harmonic)\n"
            "  plus its overtones at 2x, 3x ... its frequency, each quieter than the last\n"
            "  (harmonic n at 1/n strength). The dots pair every harmonic of the upper note\n"
            "  with the nearest harmonic of the base note. Total roughness adds up every\n"
            "  pair, each weighted by its quieter harmonic's strength (Sethares).\n"
            "  --harmonics 1 shows pure sine tones only.\n"
            "\n"
            "how it changes with pitch:\n"
            "  The middle panel shows every register at once. --base moves the bottom rows\n"
            "  (and the marker in the other panels). Lower down the ear's filters are wider\n"
            "  in musical terms, so thirds and fourths (and, lowest of all, fifths) get\n"
            "  rougher; a minor second is rough in every register.\n"
            "\n"
            "examples:\n"
            "  python3 -m generators.plot_beating\n"
            "  python3 -m generators.plot_beating --base 110           # an octave lower: rougher\n"
            "  python3 -m generators.plot_beating --base 880           # two octaves higher: cleaner\n"
            "  python3 -m generators.plot_beating --harmonics 1        # pure tones, no overtones\n"
            "  python3 -m generators.plot_beating --level 70           # weighted by loudness\n"
            "  python3 -m generators.plot_beating --show"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("-b", "--base", type=float, default=BASE_HZ, metavar="HZ",
                        help="frequency of the base note in Hz (default: %(default)s)")
    parser.add_argument("-n", "--harmonics", type=int, default=HARMONICS, metavar="N",
                        help="partials per note, 1 to 12 (default: %(default)s)")
    parser.add_argument("--level", type=float, nargs="?", const=DEFAULT_LEVEL, metavar="DB",
                        help="weight each harmonic by how loud it sounds (ISO 226), with each "
                             "note's fundamental at DB dB SPL, 40 to 90 (--level alone: "
                             f"{DEFAULT_LEVEL}); without it, harmonic n counts 1/n")
    add_output_args(parser, "beating.png")
    args = parser.parse_args(argv)
    if args.level is not None:
        args.filename = f"beating_{args.level:g}db.png"
        if not 40 <= args.level <= 90:
            parser.error("--level must be between 40 and 90 dB")
    if not 1 <= args.harmonics <= 12:
        parser.error("--harmonics must be between 1 and 12")
    if not 20 <= args.base <= 2000:
        parser.error("--base must be between 20 and 2000 Hz")
    return args


def main(argv=None):
    args = parse_args(argv)
    plt = pyplot(args)
    zones = zones_at(args.base)
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    f1 = args.base
    rows = [{
        "key": iv.key, "name": iv.name, "text": iv.text,
        "just": close_pairs(f1, f1 * float(iv.just), args.harmonics, args.level),
        "equal": close_pairs(f1, f1 * iv.equal, args.harmonics, args.level),
        "rough_just": total_roughness(f1, f1 * float(iv.just), args.harmonics,
                                      level=args.level),
        "rough_equal": total_roughness(f1, f1 * iv.equal, args.harmonics, level=args.level),
    } for iv in simplest_first(INTERVALS[1:])]

    pitches = [PITCH_MIN * 2 ** (k / 24) for k in range(5 * 24 + 1)]
    sweep = {key: [total_roughness(f, f * float(INTERVALS_BY_KEY[key].just), args.harmonics,
                                   level=args.level) for f in pitches]
             for key, _ in REGISTER_LINES}
    ROUGH_TOP = max([max(r["rough_just"], r["rough_equal"]) for r in rows]
                    + [max(v) for v in sweep.values()])

    fig = plt.figure(figsize=(14, 18))
    LINE = 0.015
    HEADER_EXTRA = 0 if args.level is None else LINE
    outer = fig.add_gridspec(4, 2, height_ratios=[1.35, 0.38, 1.5, 4], width_ratios=[3, 1.55],
                             hspace=0.4, wspace=0.14, left=0.12, right=0.97, top=0.885 - HEADER_EXTRA,
                             bottom=0.05)


    axc = fig.add_subplot(outer[0, 0])
    shade_zones(axc, zones)
    xs = [X_MAX * k / 400 for k in range(401)]

    def curve(f):
        return [roughness(f, f + hz_for_bands(f, x)) for x in xs]

    for f, label_x in ((55, 2.3), (880, 1.0)):
        if abs(math.log2(f / args.base)) > 0.5:
            ys_f = curve(f)
            axc.plot(xs, ys_f, color=INK_2, lw=1.2, ls=(0, (1, 1.5)), alpha=0.8, zorder=2)
            k = round(label_x / X_MAX * (len(xs) - 1))
            axc.text(label_x, ys_f[k] + 0.04, f"at {note_name(f)}", ha="left",
                     va="bottom", fontsize=8.5, color=INK_2)
    ys = curve(args.base)
    axc.fill_between(xs, ys, color=INK, alpha=0.08, lw=0)
    axc.plot(xs, ys, color=INK, lw=2, zorder=3)
    peak_hz = roughest_hz(args.base)
    peak = band_separation(args.base, args.base + peak_hz)
    axc.annotate(f"roughest at {note_name(args.base)}: {peak:.2f} ERB apart "
                 f"({peak_hz:.0f} Hz, pure tones)", xy=(peak, 1),
                 xytext=(peak + 0.25, 0.93), fontsize=9, color=INK, va="center",
                 bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.85),
                 arrowprops=dict(arrowstyle="-", color=INK_2, lw=0.8))
    for zone in zones:
        axc.text((zone.low + min(zone.high, X_MAX)) / 2, 1.12, zone.name, ha="center",
                 va="center", fontsize=9, color=INK_2)
    zone_handles = [
        Patch(facecolor=ZONE_FILL[z.name], edgecolor=GRID,
              label=textwrap.fill(f"{z.name}: {z.heard_as}. {z.channels[0].upper()}"
                                  f"{z.channels[1:]}.", 58))
        for z in zones]
    leg = axc.legend(handles=zone_handles, loc="upper left", bbox_to_anchor=(0.0, -0.04),
                     ncol=2, fontsize=8.5, frameon=False, labelcolor=INK, handlelength=1.4,
                     handleheight=1.4, labelspacing=0.9, columnspacing=2.0,
                     title=textwrap.fill(
                         "One principle, four results. Each channel of the ear hears only the "
                         "sum of what falls in its band; how far apart two tones are decides "
                         f"what that sum sounds like. Zones and the bold curve are for "
                         f"{note_name(args.base)}; the dotted curves show the peak moving "
                         "with pitch.", 120),
                     title_fontsize=9, alignment="left")
    leg.get_title().set_color(INK)
    axc.set_xlim(0, X_MAX)
    axc.set_ylim(0, 1.2)
    axc.set_yticks([0, 1])
    axc.set_yticklabels(["0", "max"])
    axc.tick_params(axis="x", labelbottom=False)
    tidy_axes(axc)
    axc.set_title("How rough two pure tones sound, by how far apart they are (in ERBs)",
                  loc="left", fontsize=11, color=INK, pad=22)
    axc.set_ylabel("roughness", fontsize=10, color=INK_2)

    axp = fig.add_subplot(outer[0, 1])
    fs = [55 * 2 ** (k / 40) for k in range(6 * 40 + 1)]


    INTERVAL_TICKS = [(1, "m2"), (2, "M2"), (3, "m3"), (4, "M3"), (5, "P4"), (7, "P5"),
                      (12, "octave")]
    for st, _ in INTERVAL_TICKS:
        axp.axhline(st, color=INK_2, lw=0.7, alpha=0.45, zorder=2)
    ZONE_LABEL_AT = {"slow beats": (90, 1.0), "rough": (175, 3.4), "fading": (2000, 1.7),
                     "separate bands": (900, 6.0)}


    zones_by_pitch = [zones_at(f) for f in fs]      # the slow-beat edge moves with pitch
    for k, zone in enumerate(zones):
        lows = [zone_edge(f, zs[k].hz_low) for f, zs in zip(fs, zones_by_pitch)]
        highs = [zone_edge(f, zs[k].hz_high) for f, zs in zip(fs, zones_by_pitch)]
        axp.fill_between(fs, lows, highs, color=ZONE_FILL[zone.name], lw=0, zorder=1)
        if zone.low > 0:
            axp.plot(fs, lows, color=INK_2, lw=1.1, zorder=1.5)
        pitch, label_y = ZONE_LABEL_AT[zone.name]
        axp.text(pitch, label_y, zone.name, ha="center", va="center",
                 fontsize=8.5, color=INK_2, zorder=4)
    axp.axvspan(55, MEASURED_FROM_HZ, facecolor="none", edgecolor=INK_2, hatch="////",
                lw=0, alpha=0.35, zorder=1.6)
    axp.axvline(MEASURED_FROM_HZ, color=INK_2, lw=0.8, zorder=1.6)
    axp.text(math.sqrt(55 * MEASURED_FROM_HZ), 19, f"extrapolated\nbelow {MEASURED_FROM_HZ} Hz",
             ha="center", va="center", fontsize=7.5,
             color=INK, zorder=4, linespacing=1.15,
             bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
    axp.plot(fs, [semitones_above(f, erb(f)) for f in fs], color=INK, lw=0.9,
             ls=(0, (6, 2, 1, 2)), zorder=3)
    # TODO: consider removing the dashed "roughest interval" line. It isn't measured data:
    # it's derived from Sethares' straight-line fit (and extrapolated below
    # MEASURED_FROM_HZ), it adds little beyond the zone shading, and it draws attention
    # it doesn't earn. Removing it means also removing its annotation below and the
    # "roughest separation" entry in the legend at the end of main().
    axp.plot(fs, [semitones_above(f, roughest_hz(f)) for f in fs], color=INK, lw=1.2, ls="--",
             zorder=3)
    axp.axvline(args.base, color=INK_2, lw=1, ls=":", zorder=2)
    axp.text(args.base * 1.06, 18, f"base\n{note_name(args.base)}", fontsize=8.5,
             color=INK_2, va="center")
    LINE_LABEL = dict(fontsize=8.5, color=INK, ha="center", va="center", zorder=2.5,
                      bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85),
                      arrowprops=dict(arrowstyle="-", color=INK, lw=0.8))
    axp.annotate("one ERB: one filter\nwidth (reference)",
                 xy=(2600, semitones_above(2600, erb(2600))),
                 xytext=(2500, 13), **{**LINE_LABEL, "fontsize": 8})
    axp.annotate("dashed line: roughest interval at each pitch",
                 xy=(700, semitones_above(700, roughest_hz(700))), xytext=(3450, 0.335),
                 **{**LINE_LABEL, "va": "bottom", "ha": "right", "fontsize": 8})
    axp.set_yscale("log")
    octave_axis(axp, 55, 3520)
    axp.set_xticklabels([note_name(f) for f in axp.get_xticks()])
    axp.set_ylim(BAND_Y_MIN, BAND_Y_MAX)
    axp.set_yticks([st for st, _ in INTERVAL_TICKS])
    # Text, not tick labels: m3, M3 and P4 crowd together on a log scale and need nudging
    # apart, and tick labels are rebuilt on every draw, which would drop the nudges.
    from matplotlib.transforms import ScaledTranslation, blended_transform_factory
    axp.set_yticklabels([])
    nudge = {"P4": 2.5, "M3": -1.5, "m3": -2.5}
    at_left = blended_transform_factory(axp.transAxes, axp.transData)
    for st, label in INTERVAL_TICKS:
        axp.text(-0.015, st, label, ha="right", va="center", fontsize=8.5, color=INK_2,
                 transform=at_left + ScaledTranslation(0, nudge.get(label, 0) / 72,
                                                        fig.dpi_scale_trans))
    axp.minorticks_off()
    tidy_axes(axp, "pitch of the lower note")
    # With no tick labels to push it out, the title needs its own padding past the names.
    axp.set_ylabel("interval above it", fontsize=10, color=INK_2, labelpad=38)
    axp.set_title("Which intervals are rough at each pitch (pure tones)",
                  loc="left", fontsize=11, color=INK, pad=22)
    axp.text(0, -0.3, "How to read it: pick a pitch, read up. An interval in the pink\n"
             "zones sounds rough there. The zones shrink (in semitones) as\n"
             "pitch rises, because a filter is a smaller share of a higher\n"
             f"note. Hatched: below {MEASURED_FROM_HZ} Hz (about {note_name(MEASURED_FROM_HZ)}), "
             "where no\nmeasurements exist and the curves are extrapolated.",
             transform=axp.transAxes, fontsize=8.5, color=INK_2, va="top",
             linespacing=1.3)

    axg = fig.add_subplot(outer[2, :])
    for key, color in REGISTER_LINES:
        vals = sweep[key]
        axg.plot(pitches, vals, color=color, lw=2, zorder=3)
        axg.scatter([pitches[-1]], [vals[-1]], s=24, color=color, zorder=4)
    ends = sorted((sweep[key][-1], key) for key, _ in REGISTER_LINES)
    label_ys = spread_apart([y for y, _ in ends], gap=0.075 * ROUGH_TOP,
                            floor=0.05 * ROUGH_TOP)
    for (y_line, key), y in zip(ends, label_ys):
        if abs(y - y_line) > 0.01 * ROUGH_TOP:
            axg.plot([PITCH_MAX, PITCH_MAX * 1.025], [y_line, y], color=INK_2, lw=0.7,
                     clip_on=False)
        axg.text(PITCH_MAX * 1.03, y, key, ha="left", va="center", fontsize=10, color=INK,
                 fontweight="bold")
    axg.axvline(args.base, color=INK_2, lw=1, ls=":", zorder=2)
    axg.text(args.base * 1.03, 1.06 * ROUGH_TOP, f"base note in the rows below ({note_name(args.base)})",
             fontsize=8.5, color=INK_2, va="bottom")
    low_note = ("Low down, the ear's filters are wide in musical\n"
                "terms, so thirds and fourths turn rough, and\n"
                "fifths too below about A2. Below ~125 Hz the\n"
                "curve is extrapolated: least certain region." if args.level is None else
                "Thirds, fourths and fifths still roughen going\n"
                "down, but level off below about A2: the ear is\n"
                "less sensitive there, so the lowest harmonics\n"
                "count for less. Below ~125 Hz: extrapolated.")
    axg.text(PITCH_MIN * 1.06, 0.03 * ROUGH_TOP, low_note,
             fontsize=9, color=INK, va="bottom", zorder=5,
             bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.85))
    axg.annotate("Up high a filter is only a couple of semitones wide: wider\n"
                 "intervals clean up, but the minor second stays inside it.",
                 xy=(PITCH_MAX * 0.8, sweep["m2"][-11]),
                 # Weighted, the minor second stays high until A5: go above every curve.
                 xytext=((PITCH_MAX * 0.5, 0.85 * ROUGH_TOP) if args.level is None else
                         (PITCH_MAX * 0.97, 1.0 * ROUGH_TOP)),
                 ha="center" if args.level is None else "right", fontsize=9, color=INK,
                 bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.85),
                 arrowprops=dict(arrowstyle="-", color=INK_2, lw=0.8))
    octave_axis(axg, PITCH_MIN, PITCH_MAX)
    axg.set_ylim(0, 1.12 * ROUGH_TOP)
    axg.grid(axis="y", color=GRID, lw=0.8)
    axg.set_axisbelow(True)
    tidy_axes(axg, "base note (the upper note moves with it), just intonation")
    axg.set_ylabel(f"total roughness\n({ROUGHNESS_UNIT.replace(' at ', chr(10) + 'at ')})",
                   fontsize=9, color=INK_2)
    axg.set_title("Same interval, different register: roughness as the whole interval moves "
                  "up the keyboard", loc="left", fontsize=11, color=INK, pad=10)

    inner = outer[3, :].subgridspec(1, 3, width_ratios=[3, 1.05, 0.5], wspace=0.06)
    axb = fig.add_subplot(inner[0, 0], sharex=axc)
    # No zone shading: zone edges depend on each pair's own pitch, so rings mark rough pairs.
    axb.grid(axis="x", color=GRID, lw=0.8)
    axb.set_axisbelow(True)


    for i, r in enumerate(rows):
        axb.axhline(i + 0.5, color=GRID, lw=0.8, zorder=0.5)
        for kind, dy, color in (("just", -0.16, JUST_COLOR), ("equal", 0.16, EQUAL_COLOR)):
            dots_by_separation = {}
            for bands, loud, hz, rough in r[kind]:
                if hz > COINCIDENT_HZ:
                    old_loud, old_rough = dots_by_separation.get(round(bands, 4), (0, False))
                    dots_by_separation[round(bands, 4)] = (old_loud + loud, old_rough or rough)
            pts = sorted(dots_by_separation.items())
            axb.scatter([min(b, X_MAX * 0.995) for b, _ in pts], [i + dy] * len(pts),
                        s=[size(l) for _, (l, _) in pts], color=color,
                        edgecolors=[INK if rough else "white" for _, (_, rough) in pts],
                        linewidths=[1.6 if rough else 1 for _, (_, rough) in pts],
                        zorder=3, clip_on=False)
    axb.set_xlim(0, X_MAX)
    axb.set_ylim(len(rows) - 0.5, -0.95)
    axb.set_yticks(range(len(rows)))
    axb.set_yticklabels([f"{r['name']}   {r['text']}" for r in rows], fontsize=10.5, color=INK)
    axb.tick_params(axis="y", pad=8)
    tidy_axes(axb, f"how far apart two harmonics are, in ERBs (dots past {X_MAX:g} sit at "
               "the right edge)")
    axb.set_title(f"Each interval's close harmonic pairs, base note {note_name(args.base)} "
                  f"({args.base:g} Hz), {args.harmonics} harmonic"
                  f"{'s' if args.harmonics > 1 else ''} per note",
                  loc="left", fontsize=11, color=INK, pad=10)

    axr = fig.add_subplot(inner[0, 1], sharey=axb)
    for i, r in enumerate(rows):
        axr.axhline(i + 0.5, color=GRID, lw=0.8, zorder=0.5)
        for kind, dy, color in (("rough_just", -0.16, JUST_COLOR),
                                ("rough_equal", 0.16, EQUAL_COLOR)):
            v = r[kind]
            axr.barh(i + dy, v, height=0.28, color=color, zorder=2)
            axr.text(v + 0.03 * ROUGH_TOP, i + dy, f"{v:.2f}", va="center", fontsize=8, color=INK_2)
    axr.set_xlim(0, 1.3 * ROUGH_TOP)
    axr.set_xticks([])
    axr.tick_params(axis="y", labelleft=False)
    tidy_axes(axr)
    axr.spines["bottom"].set_visible(False)
    axr.text(0.0, -0.65, "total roughness\n(same units as above)", ha="left", va="center",
             fontsize=9, color=INK_2)

    axl = fig.add_subplot(inner[0, 2], sharey=axb)
    for i, r in enumerate(rows):
        axl.axhline(i + 0.5, color=GRID, lw=0.8)
        for kind, dy, color in (("just", -0.16, JUST_COLOR), ("equal", 0.16, EQUAL_COLOR)):
            locked = sum(hz <= COINCIDENT_HZ for _, _, hz, _ in r[kind])
            axl.scatter([0.3], [i + dy], s=30, color=color, edgecolors="white", linewidths=1)
            axl.text(0.6, i + dy, str(locked) if locked else "–", ha="center", va="center",
                     fontsize=10, color=INK if locked else INK_2)
    axl.set_xlim(0, 1)
    axl.text(0.45, -0.65, "locked\npairs", ha="center", va="center", fontsize=9, color=INK_2)
    axl.axis("off")

    limits = ("Model limits (helpers/hearing.py): loudness is ignored, so low notes count as "
              "loud as high ones although the ear is less sensitive low down; harmonic n is "
              "assumed\nat strength 1/n, and each pair is weighted by its quieter harmonic "
              "(Sethares); below about 125 Hz the roughness curve is extrapolated. Scores "
              "are relative, not in aspers." if args.level is None else
              "Weighted by loudness: harmonic n at amplitude 1/n, each counted by how loud it "
              f"sounds (ISO 226), with fundamentals at {args.level:g} dB SPL; each pair is "
              "weighted by its quieter\nharmonic (Sethares). Below about 125 Hz the roughness "
              "curve is extrapolated. Scores are relative, not in aspers; compare with other "
              "charts at the same level.")
    fig.text(0.12, 0.004, limits,
             fontsize=8.5, color=INK_2, va="bottom", linespacing=1.3)
    fig.suptitle("Why some intervals sound rough: the ear's auditory filters"
                 + ("" if args.level is None else f" (loudness-weighted at {args.level:g} dB)"),
                 fontsize=15,
                 color=INK, y=0.975)
    # One text per line: a wrapped text grows upward from its baseline, over the line above.
    subtitle = [
        "The ear sorts sound into frequency channels. Two tones in the same channel swell "
        "and fade together; for pure tones it sounds roughest about 18 Hz apart at A1, "
        "rising to about 50 Hz at A6.",
        "A channel (one ERB) is about 31 Hz wide at A1 and 48 Hz at A3, widening higher up: "
        "the same interval sounds rougher low down and cleaner up high.",
    ]
    if args.level is not None:
        subtitle.append("Counting loudness, low harmonics are quieter to the ear, so the low "
                        "register is less rough than filter widths alone suggest (middle "
                        "panel).")
    for k, line in enumerate(subtitle):
        fig.text(0.5, 0.954 - LINE * k, line, ha="center", fontsize=10.5, color=INK_2)
    handles = [
        Line2D([], [], ls="", marker="o", ms=8, color=JUST_COLOR, mec="white",
               label="just intonation"),
        Line2D([], [], ls="", marker="o", ms=8, color=EQUAL_COLOR, mec="white",
               label="equal temperament"),
        Line2D([], [], ls="", marker="o", ms=4, color=INK_2, mec="white",
               label="bigger dot = louder pair"),
        Patch(facecolor=ROUGH_FILL, label="rough zone"),
        Line2D([], [], color=INK, lw=1.2, ls="--", label="roughest separation"),
        Line2D([], [], ls="", marker="o", ms=8, color="white", mec=INK, mew=1.6,
               label="dark ring = rough at its own pitch"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.932 - HEADER_EXTRA), ncol=6,
               frameon=False, fontsize=9.5, labelcolor=INK)

    finish(fig, args)


if __name__ == "__main__":
    main()
