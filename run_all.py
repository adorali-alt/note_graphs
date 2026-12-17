#!/usr/bin/env python3
"""Regenerate every chart (PNGs and the animated GIFs) with one command.

Run with --help for the options and the list of files. Requires matplotlib and plotly.
"""
import argparse
import importlib
import importlib.util
import sys
import traceback

from helpers.cli import OUT_DIR, interval_key
from helpers.interval_data import DEFAULT_TOLERANCE, INTERVAL_KEYS

DEFAULT_INTERVAL = "m2"
# Interactive pages with no still twin.
WEB_ONLY = [("generators.plot_pickup_web", [])]
WEB_TWINS = {"generators.plot_circle", "generators.plot_beating", "generators.plot_harmonics",
             "generators.plot_takagi", "generators.plot_repeat"}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Regenerate every chart, by running each generator in generators/.",
        epilog=(
            "charts written (in DIR):\n"
            "  interval_circle.png             octave circle, just vs equal temperament\n"
            "  waveform_repeat.png             how quickly two notes' waves line up again\n"

            "  beating.png                     why intervals sound rough: the ear's filters\n"
            "  beating_70db.png                the same, each harmonic weighted by loudness\n"
            "  harmonic_roughness_<NAME>.png   harmonic roughness for --interval, named after\n"
            "                                  the interval, e.g. ..._minor_second.png,\n"
            "                                  and ..._70db.png weighted by loudness\n"
            "  string_modes.gif                a plucked string's modes and their sum (animated)\n"
            "  power_chord_strings.gif         a power chord on three strings, 2 : 3 : 4 (animated)\n"
            "  major_chord_strings.gif         the same with the major third added, 2 : 3 : 4 : 5\n"
            "  minor_chord_strings.gif         the same with the minor third, 10 : 15 : 20 : 24\n"
            "  minor_add_flat9_chord_strings.gif, diminished_chord_strings.gif,\n"
            "  diminished_7th_chord_strings.gif   more chords, whose patterns are too long\n"
            "                                  to loop: two cycles of the root each\n"
            "  takagi_curve.png                strings stacked in octaves: the Takagi fractal\n"
            "  power_chord_pickup.html         what one pickup hears as harmonics are added\n"
            "  *.html                          each PNG chart also as an interactive page\n"
            "                                  (Plotly; the GIFs stay GIFs)\n"
            "\n"
            "Each chart has more options of its own: run one generator by itself, from this\n"
            "folder, as a module, for example\n"
            "  python3 -m generators.plot_harmonics m3 --show\n"
            "  python3 -m generators.plot_beating --help\n"
            "The terminal charts (generators.plot_intervals, generators.plot_numberline)\n"
            "print instead of saving, so they are not run here.\n"
            "\n"
            "examples:\n"
            "  python3 run_all.py                    # every chart, saved in plots/\n"
            f"  python3 run_all.py -t {DEFAULT_TOLERANCE / 2:<6g}          # stricter near misses\n"
            "  python3 run_all.py -i m3              # harmonic chart for the minor third\n"
            "  python3 run_all.py -d ~/Desktop/out   # save somewhere else"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("-d", "--outdir", default=str(OUT_DIR), metavar="DIR",
                        help="folder for the charts, created if needed (default: plots/ in "
                             "this folder)")
    parser.add_argument("-i", "--interval", default=DEFAULT_INTERVAL, type=interval_key,
                        metavar="KEY",
                        help="interval for the harmonic roughness chart, one of "
                             f"{', '.join(INTERVAL_KEYS)}; case-sensitive: m = minor, "
                             "M = major (default: %(default)s)")
    parser.add_argument("-t", "--tolerance", type=float, default=DEFAULT_TOLERANCE,
                        metavar="CYCLES",
                        help="near-miss tolerance for the waveform chart, in cycles, above "
                             f"0 and at most 0.5 (default: %(default)s, which is "
                             f"{DEFAULT_TOLERANCE * 360:g} degrees)")
    parser.add_argument("--no-flipped", dest="flipped", action="store_false",
                        help="leave flipped near misses and exact flipped repeats off the "
                             "waveform chart")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if not all(importlib.util.find_spec(m) for m in ("matplotlib", "plotly")):
        sys.exit("matplotlib or plotly is not installed. Run `python3 install_deps.py` "
                 "(it is in this folder) and try again.")

    out = ["-d", args.outdir]
    jobs = [
        ("generators.plot_circle", out),
        ("generators.plot_beating", out),
        ("generators.plot_beating", ["--level", *out]),
        ("generators.plot_harmonics", [args.interval, *out]),
        ("generators.plot_harmonics", [args.interval, "--level", *out]),
        ("generators.plot_string", out),
        ("generators.plot_power_chord", out),
        ("generators.plot_power_chord", ["--third", *out]),
        ("generators.plot_power_chord", ["--minor", *out]),
        *[("generators.plot_power_chord", ["--chord", chord, *out])
          for chord in ("minor-add-b9", "diminished", "diminished-7th")],
        ("generators.plot_takagi", out),
        ("generators.plot_repeat", ["--tolerance", str(args.tolerance), *out]
         + ([] if args.flipped else ["--no-flipped"])),
    ]
    # Each still chart also as an interactive page, with the same options.
    jobs += [(f"{module}_web", argv_for_chart) for module, argv_for_chart in jobs
             if module in WEB_TWINS]
    jobs += [(module, [*argv_for_chart, *out]) for module, argv_for_chart in WEB_ONLY]
    failed = []
    for module, argv_for_chart in jobs:
        try:
            importlib.import_module(module).main(argv_for_chart)
        except SystemExit as e:            # argparse errors inside a generator
            if e.code:
                failed.append(module)
        except Exception:                  # one broken chart shouldn't stop the others
            traceback.print_exc()
            failed.append(module)
    if failed:
        sys.exit(f"{len(failed)} of {len(jobs)} charts failed: {', '.join(failed)}")
    print(f"Done: {len(jobs)} chart scripts in {args.outdir}")


if __name__ == "__main__":
    main()
