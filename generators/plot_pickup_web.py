#!/usr/bin/env python3
"""What one pickup hears from a chord, as each string's harmonics are added: an
interactive web page, with Plotly.

The waveform repeat chart treats every note as a pure sine wave. A plucked string isn't
one: it vibrates in many modes at once (harmonics 1, 2, 3 ... of its own note), as
strong as the pick stroke excites them (helpers/strings.py). This page uses the same
strings as plot_power_chord.py and lets a slider add harmonics one at a time, from 1
(pure sines) to --harmonics, so you can watch the waveform at the pickup change.

It shows two things the pickup could be said to "hear":
  * the string's displacement over the pickup (what the animation's pickup lanes show);
  * the pickup's output: a magnetic pickup's voltage follows how fast the string moves
    past it, not where it is, which weights harmonic k of a string by k times that
    string's frequency. High harmonics count for much more here.
and, for the most harmonics, the chord's spectrum at the pickup: how strongly each
frequency arrives, split by string. Strings sharing a frequency add up there.

Two things filter what reaches the pickup: the pick position (a mode with a still point
where the string is picked isn't excited) and the pickup position (a mode with a still
point over the pickup isn't heard). Both use the strings' own lengths, as fretted.

Same model limits as the animation: ideal, undamped, perfectly flexible strings, all
plucked to the same height at the same spot, one pickup sensing one point.

Run with --help for the options. Requires plotly.
"""
import argparse
import math
from argparse import Namespace

import numpy as np

from generators.plot_power_chord import CHORDS, DEFAULT_PICK, build_strings, chord_step
from helpers.chart_style import INK, INK_2
from helpers.cli import add_output_args
from helpers.notes import note_name, uses_sharps
from helpers.strings import mode_shape
from helpers.web import esc, figure_html, style, table_html, write_page

DEFAULT_HARMONICS = 16
POINTS = 900


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=("Write an interactive page showing how each string's harmonics change "
                     "the waveform one pickup hears from a chord."),
        epilog=("examples:\n"
                "  python3 -m generators.plot_pickup_web                 # E5 power chord\n"
                "  python3 -m generators.plot_pickup_web --chord major\n"
                "  python3 -m generators.plot_pickup_web -p 0.4          # picked nearer the middle\n"
                "  python3 -m generators.plot_pickup_web --equal --show"),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--chord", choices=list(CHORDS), default="power",
                        help="which chord, as in plot_power_chord (default: %(default)s)")
    parser.add_argument("--fret", type=int, default=0, metavar="N",
                        help="fret of the root on the low E string, 0 to 12 (default: 0)")
    parser.add_argument("--equal", action="store_true",
                        help="tune in equal temperament instead of pure ratios")
    parser.add_argument("-p", "--pick", type=float, default=DEFAULT_PICK, metavar="FRACTION",
                        help="pick distance from the bridge, as a fraction of the open "
                             "string, 0.05 to 0.4 (default: %(default)s)")
    parser.add_argument("-n", "--harmonics", type=int, default=DEFAULT_HARMONICS, metavar="N",
                        help="most harmonics per string on the slider, 2 to 24 "
                             "(default: %(default)s)")
    add_output_args(parser, "power_chord_pickup.html")
    args = parser.parse_args(argv)
    args.filename = CHORDS[args.chord][1].replace("_strings.gif", "_pickup.html")
    if not 0 <= args.fret <= 12:
        parser.error("--fret must be between 0 and 12")
    if not 0.05 <= args.pick <= 0.4:
        parser.error("--pick must be between 0.05 and 0.4")
    if not 2 <= args.harmonics <= 24:
        parser.error("--harmonics must be between 2 and 24")
    return args


def mode_terms(st, t, velocity):
    """One row per harmonic k of string `st`: its contribution at the pickup over time t
    (in cycles of the unplayed note). Displacement: a_k sin(k pi x) cos(2 pi k n t).
    Velocity (the pickup's output): the time derivative, so each term is also scaled by
    its frequency k n (and becomes a sine). Units are relative."""
    rows = []
    for k, a in enumerate(st["amps"], start=1):
        weight = a * float(mode_shape(k, st["pickup_at"]))
        phase = 2 * math.pi * k * st["number"] * t
        rows.append(-weight * k * st["number"] * np.sin(phase) if velocity
                    else weight * np.cos(phase))
    return np.array(rows)


def crest(y):
    """Peak over RMS: 1.41 for a sine, higher the spikier the wave."""
    rms = float(np.sqrt(np.mean(y ** 2)))
    return float(np.max(np.abs(y))) / rms if rms else 0.0


def waveform_figure(strings, t, n_max, velocity, low):
    """Lanes for each string and their sum, with a slider for harmonics per string."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    n_str = len(strings)
    terms = [mode_terms(st, t, velocity) for st in strings]
    cum = [np.cumsum(tm, axis=0) for tm in terms]          # cum[s][k-1]: first k harmonics
    lanes = n_str + 1
    fig = make_subplots(rows=lanes, cols=1, shared_xaxes=True, vertical_spacing=0.03,
                        row_heights=[1] * n_str + [1.6])
    tr = [round(float(x), 4) for x in t]
    for k in range(1, n_max + 1):
        total = sum(c[k - 1] for c in cum)
        for lane in range(lanes):
            if lane < n_str:
                st = strings[lane]
                y, color, name = cum[lane][k - 1], st["color"], f"{st['name']} ({st['note']})"
            else:
                y, color, name = total, INK, "all strings: what the pickup gets"
            fig.add_trace(go.Scatter(
                x=tr, y=[round(float(v), 4) for v in y], mode="lines", name=name,
                line=dict(color=color, width=2.2 if lane == n_str else 1.6),
                visible=k == n_max, showlegend=False,
                hovertemplate=f"{esc(name)}, {k} harmonic{'s' if k > 1 else ''}: "
                "%{y:.3f} at %{x:.3f}<extra></extra>"), row=lane + 1, col=1)
    # Fixed y ranges per lane, so moving the slider compares like with like.
    for lane in range(lanes):
        ys = ([sum(c[k] for c in cum) for k in range(n_max)] if lane == n_str else
              list(cum[lane]))
        lim = max(float(np.max(np.abs(y))) for y in ys) * 1.1 or 1
        label = ("all strings" if lane == n_str else strings[lane]["note"])
        fig.update_yaxes(row=lane + 1, col=1, range=[-lim, lim], showticklabels=False,
                         title_text=label, title_font=dict(size=12, color=INK),
                         zeroline=True, zerolinecolor="#d8d8d8", fixedrange=True)
    fig.update_xaxes(row=lanes, col=1, title_text=f"time, in cycles of {low}")
    per = lanes
    steps = []
    for k in range(1, n_max + 1):
        visible = [False] * (per * n_max)
        visible[(k - 1) * per:k * per] = [True] * per
        steps.append(dict(method="update", label=str(k), args=[{"visible": visible}]))
    fig.update_layout(sliders=[dict(active=n_max - 1, steps=steps, x=0, len=1, y=-0.1,
                                    pad=dict(t=30), currentvalue=dict(
                                        prefix="harmonics per string: ",
                                        font=dict(size=13)))])
    style(fig, 120 * lanes + 260, legend=False, margin=dict(l=90, r=30, t=30, b=130))
    return fig, cum


def spectrum_figure(strings, low, unplayed_hz, sharps):
    """Each frequency's amplitude at the pickup, split by string: displacement and
    output side by side."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.08,
                        subplot_titles=["string displacement at the pickup",
                                        "pickup output (velocity)"])
    for a in fig.layout.annotations:
        a.update(font=dict(size=13, color=INK))
    for col, velocity in ((1, False), (2, True)):
        for st in strings:
            xs, ys, text = [], [], []
            for k, a in enumerate(st["amps"], start=1):
                amp = a * float(mode_shape(k, st["pickup_at"]))
                if velocity:
                    amp *= k * st["number"]
                pos = k * st["number"]
                xs.append(round(pos, 4))
                ys.append(round(amp, 5))
                hz = k * st["hz"]
                text.append(f"{st['name']}, harmonic {k}: {note_name(hz, sharps)}, "
                            f"{hz:.0f} Hz")
            fig.add_trace(go.Bar(x=xs, y=ys, marker_color=st["color"], width=0.8,
                                 name=f"{st['name']} ({st['note']})", legendgroup=st["name"],
                                 showlegend=col == 1, text=text, textposition="none",
                                 hovertemplate="%{text}<br>amplitude %{y:.4f}<extra></extra>"),
                          row=1, col=col)
        fig.update_xaxes(row=1, col=col, title_text=f"frequency, in harmonics of {low} "
                         f"({unplayed_hz:.1f} Hz)", dtick=4)
        fig.update_yaxes(row=1, col=col, title_text="amplitude (relative)" if col == 1 else None,
                         zeroline=True, zerolinecolor="#bdbdbd")
    style(fig, 440, margin=dict(l=70, r=30, t=80, b=60))
    fig.update_layout(barmode="relative", bargap=0, legend=dict(y=1.12))
    return fig


def main(argv=None):
    args = parse_args(argv)
    n = args.harmonics
    root, strings = build_strings(Namespace(chord=args.chord, fret=args.fret,
                                            equal=args.equal, pick=args.pick, modes=n))
    pattern_step, step = chord_step(Namespace(chord=args.chord))
    window = pattern_step != step
    sharps = uses_sharps(root) and not args.chord.startswith("diminished")
    unplayed_hz = root / step
    low = note_name(unplayed_hz, sharps)
    for st in strings:
        st["note"] = note_name(st["hz"], sharps)
    pitch = note_name(root, sharps).rstrip("-0123456789")
    chord = ("Power chord " if args.chord == "power" else "") + pitch + CHORDS[args.chord][0]
    tuning = "equal temperament" if args.equal else "pure ratios"
    t = np.linspace(0, 1, POINTS)

    disp_fig, disp = waveform_figure(strings, t, n, False, low)
    vel_fig, vel = waveform_figure(strings, t, n, True, low)
    shown = sorted({1, 2, 3, 4, 6, 8, n} & set(range(1, n + 1)))
    rows = []
    for k in shown:
        d = sum(c[k - 1] for c in disp)
        v = sum(c[k - 1] for c in vel)
        rows.append([f"{k}", f"{crest(d):.2f}", f"{crest(v):.2f}"])

    numbers = " : ".join(f"{st['number']:.4g}" for st in strings)
    notes = ", ".join(st["note"] for st in strings)
    intro = f"""<div class="prose">
<h1>What the pickup hears: {esc(chord)}, harmonic by harmonic</h1>
<p>The waveform repeat chart draws every note as a pure sine wave, like a flute. A plucked
string isn't one: it vibrates in many modes at once, its harmonics, each at a whole multiple
of its own note and each as strong as the pick stroke excites it. Here the strings are
{notes} ({numbers}, {tuning}), all picked {args.pick:g} of the open string's length from the
bridge, with one pickup {0.08:g} from the bridge, as in the string animation.</p>
<p><b>Drag the slider</b> to give each string 1 harmonic (pure sines) up to {n}. The bottom
lane is the sum, what the pickup gets. Time runs over one cycle of {low}
({unplayed_hz:.1f} Hz), the note every string is a harmonic of; {"" if window else "the pattern repeats from there."}
{f"Pure, this chord only repeats after {pattern_step} cycles of the root, so this is a window of it." if window else ""}</p>
<h2>1. How the strings move over the pickup</h2>
<p>With one harmonic each string is a sine and the sum is a smooth, rolling wave. Add
harmonics and each string's trace sharpens into a pulse: the kink the pick put in the string
travelling back and forth and passing over the pickup. The sum becomes a train of those
pulses, one set per string, landing at fixed places in the cycle.</p>
</div>"""
    middle = f"""<div class="prose">
<h2>2. What the pickup actually outputs</h2>
<p>A magnetic pickup's voltage follows how fast the string moves past it, not where it is.
That weights each harmonic by its frequency, so the high harmonics count for much more:
the pulses turn into sharp spikes of both signs, and the sum is far spikier than the
displacement. This is closer to what reaches the amplifier, and why a guitar sounds bright
and cutting rather than flute-like.</p>
</div>"""
    spectrum = f"""<div class="prose">
<h2>3. The chord's spectrum at the pickup, with {n} harmonics</h2>
<p>Each bar is one harmonic of one string, placed at its frequency in harmonics of {low}.
Where strings share a frequency (in a pure power chord, the root's even harmonics are the
octave string's harmonics, and every 6th is the fifth's), their bars stack: those
frequencies arrive reinforced, locked in step, so the chord adds up to one rich harmonic
series of {low}. A bar's sign is its phase: negative bars started upside down, and where
signs differ, shared frequencies partly cancel.</p>
<p>Two filters shape the bars. Harmonics with a still point where the string was picked
are barely excited, and harmonics with a still point over the pickup are barely heard.
Try <code>-p 0.4</code> (picking nearer the middle) to see a different set notched out.</p>
</div>"""
    stats = f"""<div class="prose">
<h3>How spiky the sum gets</h3>
<p>Crest factor: the sum's peak over its RMS level. A pure sine is 1.41; the higher, the
spikier the wave. Displacement peaks around 6 harmonics and then eases off a little (a
pluck's harmonics fall off as 1/k², so the later ones barely move it); the pickup's output,
which weights each harmonic by its frequency, keeps getting spikier.</p></div>
{table_html(["harmonics per string", "displacement", "pickup output"], rows, numeric=(1, 2))}
<div class="prose"><p class="note">Ideal, undamped, perfectly flexible strings, all plucked
to the same height at the same spot; one pickup sensing one point. Real strings lose their
high harmonics within a second or so, and a real pickup senses a few millimetres of string
and has its own tone; both round the spikes off.</p></div>"""
    return write_page(args, f"Pickup: {chord}", [
        intro, figure_html(disp_fig), middle, figure_html(vel_fig), spectrum,
        figure_html(spectrum_figure(strings, low, unplayed_hz, sharps)), stats])


if __name__ == "__main__":
    main()
