#!/usr/bin/env python3
"""The octave circle (plot_circle.py) as an interactive web page, with Plotly.

Same picture: angle = 360 degrees x log2(ratio), so one octave is one full turn, equal
temperament sits on twelve even 30-degree steps and the just intervals drift off them.
The rim labels and the +/- cents labels move into hover text and a table below.

Run with --help for the options (the same as plot_circle's). Requires plotly.
"""
import math

from generators import plot_circle
from helpers.chart_style import EQUAL_COLOR, GRID, INK, JUST_COLOR
from helpers.interval_data import INTERVALS
from helpers.web import esc, figure_html, style, table_html, web_args, write_page

R_JUST, R_EQ = 1.0, 0.78


def degrees(ratio):
    return 360 * math.log2(ratio)


def build_figure(intervals):
    import plotly.graph_objects as go
    fig = go.Figure()
    ring = list(range(361))
    for r in (R_JUST, R_EQ):
        fig.add_trace(go.Scatterpolar(r=[r] * len(ring), theta=ring, mode="lines",
                                      line=dict(color="#d4d4d4", width=1), hoverinfo="skip",
                                      showlegend=False))
    thetas, rs = [], []
    for iv in intervals:
        thetas += [degrees(float(iv.just)), degrees(iv.equal), None]
        rs += [R_JUST, R_EQ, None]
    fig.add_trace(go.Scatterpolar(r=rs, theta=thetas, mode="lines", name="drift",
                                  line=dict(color="#9c9c9c", width=1), hoverinfo="skip",
                                  showlegend=False, legendgroup="just"))
    for name, color, symbol, radius, ratio_of in (
            ("just intonation", JUST_COLOR, "circle", R_JUST, lambda iv: float(iv.just)),
            ("equal temperament", EQUAL_COLOR, "diamond", R_EQ, lambda iv: iv.equal)):
        just_side = radius == R_JUST
        text = []
        for iv in intervals:
            off = 1200 * math.log2(float(iv.just) / iv.equal)
            ratio = (f"{iv.text} = {float(iv.just):.4f}" if just_side
                     else f"2^({iv.semitones}/12) = {iv.equal:.5f}")
            where = (f"{1200 * math.log2(float(iv.just)):.1f}¢, {off:+.1f}¢ from equal"
                     if just_side else f"{100 * iv.semitones}¢")
            text.append(f"<b>{esc(iv.name)}</b> ({iv.key}), {name}<br>{ratio}<br>{where}")
        fig.add_trace(go.Scatterpolar(
            r=[radius] * len(intervals), theta=[degrees(ratio_of(iv)) for iv in intervals],
            mode="markers", name=name, legendgroup="just" if just_side else "equal",
            marker=dict(symbol=symbol, size=13, color=color, line=dict(color="white", width=1.5)),
            text=text, hovertemplate="%{text}<extra></extra>"))
    fig.update_layout(polar=dict(
        angularaxis=dict(rotation=90, direction="clockwise", tickmode="array",
                         tickvals=[30 * k for k in range(12)],
                         ticktext=[f"<b>{iv.key}</b> · {100 * iv.semitones}¢"
                                   if iv.key != "P1" else "<b>P1 / P8</b> · 0 / 1200¢"
                                   for iv in intervals],
                         gridcolor=GRID, linecolor="#8a8a8a", ticks="outside",
                         tickfont=dict(size=12, color=INK), dtick=30),
        radialaxis=dict(visible=False, range=[0, 1.12]),
        bgcolor="white"))
    style(fig, 740, margin=dict(l=60, r=60, t=50, b=70))
    fig.update_layout(legend=dict(x=0.5, xanchor="center", y=-0.06, yanchor="top"))
    return fig


def main(argv=None):
    args = web_args(plot_circle.parse_args(argv))
    intervals = INTERVALS[:-1]                   # the octave shares the unison's spot
    rows = [[f"{esc(iv.name)} ({iv.key})", iv.text, f"{float(iv.just):.4f}",
             f"{1200 * math.log2(float(iv.just)):.1f}¢", f"{iv.equal:.5f}",
             f"{100 * iv.semitones}¢", f"{1200 * math.log2(float(iv.just) / iv.equal):+.1f}¢"]
            for iv in INTERVALS]
    intro = f"""<div class="prose">
<h1>Intervals on the octave circle: just vs equal temperament</h1>
<p>Each interval sits at an angle of 360° × log₂(ratio), so one octave is one full turn and
the octave lands back on the unison. Equal temperament
(<span style="color: {EQUAL_COLOR}">◆</span>, inner ring) falls on twelve evenly spaced
30° steps, one per 100 cents. The just intervals
(<span style="color: {JUST_COLOR}">●</span>, outer ring) drift off that grid; the grey
spokes join each just interval to its equal-tempered neighbour. The radius only separates
the two series.</p>
<p><b>Hover</b> over a point for its ratio and its distance from equal temperament.
<b>Click</b> a legend entry to hide that series.</p>
</div>"""
    table = f"""<div class="prose"><h2>The numbers</h2>
<p>A cent is a hundredth of an equal-tempered semitone, so 1200 cents is an octave. The
last column is how far each just interval is from its equal-tempered neighbour.</p></div>
{table_html(["interval", "just ratio", "decimal", "just, cents", "equal ratio",
             "equal, cents", "just − equal"], rows, numeric=(2, 3, 4, 5, 6))}"""
    return write_page(args, "Octave circle", [intro, figure_html(build_figure(intervals)),
                                              table])


if __name__ == "__main__":
    main()
