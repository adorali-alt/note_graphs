#!/usr/bin/env python3
"""The waveform repeat chart (plot_repeat.py) as an interactive web page, with Plotly.

The numbers are the same: rows come from plot_repeat.build_rows. What changes is where
the words go. Instead of small labels drawn inside the image:
  * hovering over a wave, marker or bar shows what it is and its numbers;
  * clicking a legend entry hides or shows that kind of line in every row;
  * the explanations are paragraphs on the page, and the equal-temperament columns are
    an HTML table below the chart.

Run with --help for the options (the same as plot_repeat's). Requires plotly.
"""
import html
import math

from generators import plot_repeat
from generators.plot_repeat import FAINT_ABOVE, T, build_rows, envelope_color
from helpers.chart_style import GRID, INK, INK_2, SHADE, note_color
from helpers.interval_data import BASE_HZ
from helpers.notes import note_name, ordinal
from helpers.waveforms import envelope, fundamental_heard, swell_roughness
from helpers.web import faint, figure_html, rgb, table_html, web_args, write_page

N = 600                         # samples across the window: plenty for 16 cycles
ROW_PX = 74                     # height of one row, in pixels
NOTE_NAMES = ["base note", "2nd note", "3rd note", "4th note"]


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
    return faint(text, r.beat_faint)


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
    cells = []
    for r in rows:
        root = BASE_HZ / r.q
        cells.append([html.escape(r.name), r.text,
                      faint(f"{note_name(root)}, {root:.3g} Hz",
                            not fundamental_heard(BASE_HZ, r.q)),
                      str(r.q), f"{abs(r.cents_off):.0f}¢", f"{r.slip_deg:.1f}°",
                      beat_text(r)])
    return table_html(["", "ratio", "common fundamental", "pattern length (base cycles)",
                       "off from just", "phase slip at repeat",
                       f"slow beat ({BASE_HZ:g} Hz note)"],
                      cells, numeric=(3, 4, 5, 6), section_before=n_intervals)


def page_parts(args, chart, table):
    intro = """<div class="prose">
<h1>How quickly do two notes' waves line up again?</h1>
<p>Each row plays two notes (or a chord) in just intonation, all starting in phase. A just
interval p/q repeats exactly after q cycles of the base note, which is p cycles of the
upper note. The shaded block is one full repeating pattern; rows run from the simplest
ratio to the most complex, then the chords.</p>
<p><b>Hover</b> over any line, marker or bar for its numbers. <b>Click</b> a legend
entry to hide or show it in every row; double-click to show only that one.</p>
</div>"""
    reading = f"""<div class="prose">
<h2>Reading the chart</h2>
<ul>
<li><b>Near miss</b> (hollow circle): every wave back within {args.tolerance:g} cycle
({args.tolerance * 360:.0f}°) of its starting phase before the first exact repeat.
<b>Flipped near miss</b> (hollow diamond): every wave near half a cycle from its start, so
the sum is the pattern upside down; <b>exact flipped repeats</b> (filled diamonds) happen
halfway through each pattern when p and q are both odd. These assume all notes start in
phase: landmarks to see, not to hear.</li>
<li><b>Envelope</b>: the outline the summed wave swells and fades inside. It is shaded by
how rough the closest pair of notes sounds as pure tones at {BASE_HZ:g} Hz: darker is
rougher. Notes far enough apart get their own channel in the ear, so their envelope isn't
heard.</li>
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
Greyed out when those harmonics are above the {ordinal(FAINT_ABOVE)} harmonic and too faint
to matter. Chords list each pair of notes' beat, slowest first.</p>
</div>"""
    return [intro, chart, reading, table]


def main(argv=None):
    args = web_args(plot_repeat.parse_args(argv))
    rows, n_intervals = build_rows(args)
    fig = build_figure(rows, n_intervals, args)
    return write_page(args, "Waveform repeat",
                      page_parts(args, figure_html(fig), build_table(rows, n_intervals)))


if __name__ == "__main__":
    main()
