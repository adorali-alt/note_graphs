#!/usr/bin/env python3
"""The waveform repeat chart (plot_repeat.py) as an interactive web page, with Plotly.

The numbers are the same: rows come from plot_repeat.build_rows. What changes is where
the words go. Instead of small labels drawn inside the image:
  * hovering over a wave, marker or bar shows what it is and its numbers;
  * clicking a legend entry hides or shows that kind of line in every row;
  * the explanations are paragraphs on the page, and the equal-temperament columns are
    an HTML table below the chart.

Writes one self-contained HTML page (Plotly itself loads from its CDN). Requires plotly.
"""
import argparse
import html
import math
import webbrowser

from generators.plot_repeat import FAINT_ABOVE, T, build_rows, envelope_color
from helpers.chart_style import GRID, INK, INK_2, SHADE, note_color
from helpers.cli import add_output_args, output_path
from helpers.interval_data import BASE_HZ, DEFAULT_TOLERANCE
from helpers.notes import note_name, ordinal
from helpers.waveforms import envelope, fundamental_heard, swell_roughness

N = 600                         # samples across the window: plenty for 16 cycles
ROW_PX = 74                     # height of one row, in pixels
NOTE_NAMES = ["base note", "2nd note", "3rd note", "4th note"]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Write the waveform repeat chart as an interactive HTML page.")
    parser.add_argument("-t", "--tolerance", type=float, default=DEFAULT_TOLERANCE,
                        metavar="CYCLES",
                        help="near-miss tolerance in cycles, above 0 and at most 0.5 "
                             "(default: %(default)s)")
    parser.add_argument("--no-flipped", dest="flipped", action="store_false",
                        help="leave out flipped near misses and exact flipped repeats")
    add_output_args(parser, "waveform_repeat.html")
    args = parser.parse_args(argv)
    if not 0 < args.tolerance <= 0.5:
        parser.error("--tolerance must be greater than 0 and at most 0.5 cycles")
    return args


def rgb(color):
    """A matplotlib-style (r, g, b) tuple of 0-1 floats as a CSS colour."""
    return "rgb({}, {}, {})".format(*(round(255 * c) for c in color))


def hz_text(hz):
    return f"{hz:.2g} Hz" if hz < 10 else f"{hz:.0f} Hz"


def row_label(r):
    """The y-axis label for a row: name and ratio, then its common fundamental, greyed
    out when it isn't heard as a pitch."""
    root = BASE_HZ / r.q
    faint = "" if fundamental_heard(BASE_HZ, r.q) else "; opacity: 0.5"
    later = f" · repeats at cycle {r.q}" if r.q > T else ""
    return (f"<b>{html.escape(r.name)}</b>  {r.text}<br>"
            f"<span style='font-size: 11px; color: {INK_2}{faint}'>"
            f"fund. {note_name(root)}, {root:.3g} Hz{later}</span>")


def beat_text(r):
    """The slow-beat cell for the table."""
    if len(r.counts) > 2 and r.pair_hz:
        return " · ".join(hz_text(hz).removesuffix(" Hz") for hz in r.pair_hz) + " Hz"
    if r.beat_cycles is None:
        return "none"
    text = f"{r.beat_cycles:.0f} cycles ({hz_text(BASE_HZ / r.beat_cycles)})"
    return f"<span class='faint'>{text}</span>" if r.beat_faint else text


def build_figure(rows, n_intervals, args):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    fig = make_subplots(rows=len(rows), cols=2, column_widths=[0.72, 0.28],
                        shared_xaxes="columns", vertical_spacing=0.004,
                        horizontal_spacing=0.03,
                        subplot_titles=["Sound waves, 8 cycles of the base note",
                                        "Cycles until the pattern repeats"]
                        + [""] * (2 * len(rows) - 2))
    ts = [round(T * i / (N - 1), 4) for i in range(N)]
    shown = set()                    # legend groups that already have a legend entry

    order = ["note0", "note1", "note2", "note3", "sum", "pattern", "repeat", "envelope",
             "near", "flipnear", "flip"]

    def add(trace, group, row, col):
        trace.update(legendgroup=group, showlegend=group not in shown,
                     legendrank=order.index(group) + 1)
        shown.add(group)
        fig.add_trace(trace, row=row, col=col)

    for i, r in enumerate(rows, start=1):
        amp = 1 / len(r.ratios)
        q = r.q
        if q <= T:
            add(go.Scatter(x=[0, q, q, 0, 0], y=[-1.15, -1.15, 1.15, 1.15, -1.15],
                           fill="toself", fillcolor=SHADE, line_width=0, mode="lines",
                           name="one repeating pattern", hoverinfo="skip"),
                "pattern", i, 1)
            xs, ys = [], []
            for k in range(1, T // q + 1):
                xs += [k * q, k * q, None]
                ys += [-1.15, 1.15, None]
            add(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=INK, width=1, dash="dash"),
                           name="exact repeat", hovertemplate=f"exact repeat, every {q} "
                           "base cycles<extra></extra>"),
                "repeat", i, 1)

        waves = [[round(amp * math.sin(2 * math.pi * ratio * t), 3) for t in ts] for ratio in r.ratios]
        for k, (wave, ratio, count) in enumerate(zip(waves, r.ratios, r.counts)):
            label = NOTE_NAMES[min(k, len(NOTE_NAMES) - 1)]
            add(go.Scatter(x=ts, y=wave, mode="lines", opacity=0.65,
                           line=dict(color=note_color(k), width=1.2), name=label,
                           hovertemplate=f"{label}: {note_name(BASE_HZ * ratio)}, "
                           f"{BASE_HZ * ratio:.0f} Hz, {count} cycles per pattern"
                           "<extra></extra>"),
                f"note{k}", i, 1)
        add(go.Scatter(x=ts, y=[round(sum(v), 3) for v in zip(*waves)], mode="lines",
                       line=dict(color=INK, width=1.8), name="all together (what you hear)",
                       hovertemplate=f"{html.escape(r.name)}, all notes together"
                       "<extra></extra>"),
            "sum", i, 1)

        rough = swell_roughness(r.ratios, BASE_HZ)
        env = [round(envelope(r.ratios, t), 3) for t in ts]
        color = rgb(envelope_color(rough))
        add(go.Scatter(x=ts + [None] + ts, y=env + [None] + [-e for e in env], mode="lines",
                       line=dict(color=color, width=1 + 0.6 * rough),
                       name="envelope (darker = rougher)",
                       hovertemplate=f"envelope: swell and fade of the sum<br>roughness "
                       f"{rough:.2f} (0 smooth to 1 rough)<extra></extra>"),
            "envelope", i, 1)

        for group, points, symbol, fill, words in (
                ("near", r.near, "circle", "white", "near miss"),
                ("flipnear", r.flip_near, "diamond", "white", "flipped near miss"),
                ("flip", [(t, 0.0) for t in r.flips], "diamond", INK, "exact flipped repeat")):
            if not points:
                continue
            add(go.Scatter(x=[t for t, _ in points], y=[0] * len(points), mode="markers",
                           marker=dict(symbol=symbol, size=9, color=fill,
                                       line=dict(color=INK, width=1.5)),
                           name=words,
                           customdata=[err * 360 for _, err in points],
                           hovertemplate=f"{words} at cycle %{{x:.2f}}"
                           + ("" if group == "flip" else ", %{customdata:.0f}° off")
                           + "<extra></extra>"),
                group, i, 1)

        for k, count in enumerate(r.counts):
            label = NOTE_NAMES[min(k, len(NOTE_NAMES) - 1)]
            add(go.Bar(x=[count], y=[k], orientation="h", marker_color=note_color(k),
                       text=[count], textposition="outside", cliponaxis=False,
                       textfont=dict(size=10, color=INK), name=label, width=0.8,
                       hovertemplate=f"{label}: {count} cycles in one pattern"
                       "<extra></extra>"),
                f"note{k}", i, 2)

        fig.update_yaxes(row=i, col=1, range=[-1.2, 1.2], tickvals=[0],
                         ticktext=[row_label(r)], showgrid=False, zeroline=False,
                         fixedrange=True)
        fig.update_yaxes(row=i, col=2, range=[3.6, -0.6], visible=False, fixedrange=True)

    fig.update_xaxes(col=1, range=[0, T], dtick=1, gridcolor=GRID, zeroline=False,
                     showline=False)
    fig.update_xaxes(col=2, range=[0, 50], dtick=10, gridcolor=GRID, zeroline=False)
    fig.update_xaxes(row=len(rows), col=1, title_text="time, in cycles of the base note")
    fig.update_xaxes(row=len(rows), col=2, title_text="cycles in one repeating pattern")

    # A rule and a heading between the intervals and the chords.
    if n_intervals < len(rows):
        top = fig.layout[f"yaxis{2 * n_intervals + 1}"].domain[1]
        fig.add_shape(type="line", xref="paper", yref="paper", x0=0, x1=1, y0=top + 0.002,
                      y1=top + 0.002, line=dict(color=INK_2, width=1))

    fig.update_layout(
        height=ROW_PX * len(rows) + 150, margin=dict(l=210, r=30, t=60, b=60),
        template="plotly_white", font=dict(family="system-ui, sans-serif", color=INK),
        hovermode="closest", barmode="overlay", bargap=0,
        legend=dict(orientation="h", yanchor="bottom", y=1.0 + 60 / (ROW_PX * len(rows)),
                    x=0, font=dict(size=12), itemclick="toggle",
                    itemdoubleclick="toggleothers"),
    )
    for annotation in fig.layout.annotations[:2]:
        annotation.update(x=annotation.x, xanchor="left", font=dict(size=14, color=INK))
    fig.layout.annotations[0].update(x=0)
    fig.layout.annotations[1].update(x=0.72 + 0.03)
    return fig


def build_table(rows, n_intervals):
    head = ("<tr><th></th><th>ratio</th><th>common fundamental</th>"
            "<th>pattern length (base cycles)</th><th>off from just</th><th>phase slip at repeat</th>"
            f"<th>slow beat ({BASE_HZ:g} Hz note)</th></tr>")
    body = []
    for i, r in enumerate(rows):
        root = BASE_HZ / r.q
        fund = f"{note_name(root)}, {root:.3g} Hz"
        if not fundamental_heard(BASE_HZ, r.q):
            fund = f"<span class='faint'>{fund}</span>"
        cls = " class='section'" if i == n_intervals else ""
        body.append(f"<tr{cls}><th>{html.escape(r.name)}</th><td>{r.text}</td><td>{fund}</td>"
                    f"<td>{r.q}</td><td>{abs(r.cents_off):.0f}¢</td>"
                    f"<td>{r.slip_deg:.1f}°</td><td>{beat_text(r)}</td></tr>")
    return f"<table>{head}{''.join(body)}</table>"


PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Waveform repeat</title>
<style>
  :root {{ color-scheme: light; }}
  body {{ margin: 0 auto; max-width: 78rem; padding: 1.5rem 1rem 3rem; background: #fff;
         color: {ink}; font: 16px/1.55 system-ui, -apple-system, "Segoe UI", sans-serif; }}
  .prose {{ max-width: 46rem; }}
  h1 {{ margin: 0 0 .5rem; }}
  h2 {{ margin-top: 2.2rem; font-size: 1.15rem; }}
  p, li {{ color: #333; }}
  .faint {{ color: {ink2}; opacity: .6; }}
  .chart {{ overflow-x: auto; }}
  table {{ border-collapse: collapse; font-size: .92rem; margin-top: .5rem; }}
  th, td {{ padding: .3rem .8rem; text-align: left; border-bottom: 1px solid #e6e6e6; }}
  td:nth-child(n+4) {{ text-align: right; font-variant-numeric: tabular-nums; }}
  tr.section > * {{ border-top: 2px solid {ink2}; }}
  a {{ color: #0b62c4; }}
</style>
</head>
<body>
<p><a href="../index.html">← all charts</a></p>
<div class="prose">
<h1>How quickly do two notes' waves line up again?</h1>
<p>Each row plays two notes (or a chord) in just intonation, all starting in phase. A just
interval p/q repeats exactly after q cycles of the base note, which is p cycles of the
upper note. The shaded block is one full repeating pattern; rows run from the simplest
ratio to the most complex, then the chords.</p>
<p><b>Hover</b> over any line, marker or bar for its numbers. <b>Click</b> a legend
entry to hide or show it in every row; double-click to show only that one.</p>
</div>
<div class="chart">{chart}</div>
<div class="prose">
<h2>Reading the chart</h2>
<ul>
<li><b>Near miss</b> (hollow circle): every wave back within {tol:g} cycle ({tol_deg:.0f}°)
of its starting phase before the first exact repeat.
<b>Flipped near miss</b> (hollow diamond): every wave near half a cycle from its start, so
the sum is the pattern upside down; <b>exact flipped repeats</b> (filled diamonds) happen
halfway through each pattern when p and q are both odd. These assume all notes start in
phase: landmarks to see, not to hear.</li>
<li><b>Envelope</b>: the outline the summed wave swells and fades inside. It is shaded by
how rough the closest pair of notes sounds as pure tones at {base:g} Hz: darker is rougher.
Notes far enough apart get their own channel in the ear, so their envelope isn't heard.</li>
<li><b>Common fundamental</b>: the note every tone in the row is a harmonic of; one pattern
is one cycle of it. It is greyed out when it is below 30 Hz or the base note is above its
6th harmonic, since it isn't then heard as a pitch. It isn't always the musical root: a
minor triad is heard as rooted on its lowest note.</li>
</ul>
<h2>Equal temperament</h2>
<p>Equal temperament never repeats exactly. <b>Off from just</b> is the worst note's
error; <b>phase slip</b> is how far it has drifted by the time the just pattern would
repeat. The harmonics that line up in just intonation (the base note's p-th, the upper
note's q-th) drift by that slip every repeat, so they beat slowly: the <b>slow beat</b>.
Greyed out when those harmonics are above the {faint} and too faint to matter. Chords list
each pair of notes' beat, slowest first.</p>
</div>
{table}
</body>
</html>
"""


def main(argv=None):
    args = parse_args(argv)
    rows, n_intervals = build_rows(args)
    fig = build_figure(rows, n_intervals, args)
    chart = fig.to_html(full_html=False, include_plotlyjs="cdn",
                        config=dict(displaylogo=False, responsive=True))
    page = PAGE.format(chart=chart, table=build_table(rows, n_intervals), ink=INK, ink2=INK_2,
                       tol=args.tolerance, tol_deg=args.tolerance * 360, base=BASE_HZ,
                       faint=f"{ordinal(FAINT_ABOVE)} harmonic")
    out = output_path(args)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")
    if args.show:
        webbrowser.open(out.resolve().as_uri())
    else:
        print(f"saved {out}")
    return out


if __name__ == "__main__":
    main()
