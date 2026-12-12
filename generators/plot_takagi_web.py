#!/usr/bin/env python3
"""The Takagi curve chart (plot_takagi.py) as an interactive web page, with Plotly.

Same mathematics (tent, takagi and zoom_ramp come from plot_takagi). The column of small
panels that adds one string at a time becomes one chart with a slider; the zoom panels
stay side by side; the explanations are paragraphs on the page.

Run with --help for the options (the same as plot_takagi's). Requires plotly.
"""
import numpy as np

from generators import plot_takagi
from generators.plot_takagi import FULL_LEVELS, ZOOMS, height_text, takagi, tent, weight_text, zoom_ramp
from helpers.chart_style import BASE_COLOR, GRID, INK, INK_2, UPPER_COLOR
from helpers.notes import note_name
from helpers.strings import LOW_E_HZ
from helpers.web import figure_html, style, table_html, web_args, write_page

POINTS = 2049                   # 2^11 + 1: lands on every corner of up to 10 strings


def r(values, digits=5):
    """Rounded floats for the page: full precision is far below a pixel and bloats it."""
    return [round(float(v), digits) for v in values]


def build_stack(t, n, w, top):
    """One chart with a slider: string 1, then each string added in turn, the newest
    one's tents shaded."""
    import plotly.graph_objects as go
    fig = go.Figure()
    running = np.zeros_like(t)
    steps = []
    for k in range(n):
        layer = w ** k * tent(2 ** k * t)
        before, running = running, running + layer
        name = note_name(LOW_E_HZ * 2 ** k)
        fig.add_trace(go.Scatter(x=r(t), y=r(before), mode="lines", line=dict(width=0),
                                 hoverinfo="skip", showlegend=False, visible=k == n - 1))
        fig.add_trace(go.Scatter(
            x=r(t), y=r(running), mode="lines", fill="tonexty",
            fillcolor="rgba(37, 125, 224, 0.2)", line=dict(color=INK, width=1.6),
            name=f"sum of {k + 1} string{'s' if k else ''}", visible=k == n - 1,
            hovertemplate=f"{k + 1} string{'s' if k else ''} (newest: {name}, "
            f"{2 ** k} tent{'s' if k else ''} per cycle)<br>time %{{x:.3f}}, "
            "height %{y:.4f}<extra></extra>"))
        label = f"{k + 1}"
        visible = [False] * (2 * n)
        visible[2 * k] = visible[2 * k + 1] = True
        height = "full height" if k == 0 else f"{height_text(w ** k)} as tall"
        steps.append(dict(method="update", label=label,
                          args=[{"visible": visible},
                                {"title.text": f"{k + 1} string{'s' if k else ''}: "
                                 f"newest {name}, {2 ** k} tent{'s' if k else ''} per "
                                 f"cycle, {height}"}]))
    last = steps[-1]["args"][1]["title.text"]
    fig.update_layout(
        title=dict(text=last, x=0, xanchor="left", font=dict(size=14)),
        sliders=[dict(active=n - 1, steps=steps, x=0, len=1, y=-0.18, pad=dict(t=10),
                      currentvalue=dict(prefix="strings: ", font=dict(size=13)))])
    fig.update_xaxes(range=[0, 1], title_text="time, in cycles of string 1")
    fig.update_yaxes(range=[0, top], title_text="height")
    style(fig, 470, legend=False, margin=dict(l=70, r=30, t=50, b=130))
    return fig


def build_full(t, full, w, top):
    import plotly.graph_objects as go
    fig = go.Figure()
    for m in range(ZOOMS, 0, -1):
        edge = 1 / 2 ** m
        fig.add_trace(go.Scatter(x=[0, edge, edge, 0, 0], y=[0, 0, top, top, 0], fill="toself",
                                 mode="lines", line_width=0, hoverinfo="skip",
                                 fillcolor=f"rgba(244, 114, 48, {0.06 + 0.05 * m})",
                                 name=f"zoom {m}: the first 1/{2 ** m}", legendrank=m))
    fig.add_trace(go.Scatter(x=r(t), y=r(full), mode="lines", line=dict(color=INK, width=1),
                             name=f"{FULL_LEVELS} strings added", legendrank=0,
                             hovertemplate="time %{x:.4f}, height %{y:.4f}<extra></extra>"))
    if w == 0.5:
        fig.add_trace(go.Scatter(x=[1 / 3, 2 / 3], y=[2 / 3, 2 / 3], mode="markers",
                                 marker=dict(color=INK, size=8), name="highest points",
                                 legendrank=10,
                                 hovertemplate="highest point: 2/3, at t = %{x:.4f}"
                                 "<extra></extra>"))
    fig.update_xaxes(range=[0, 1], title_text="time, in cycles of string 1")
    fig.update_yaxes(range=[0, top], title_text="height")
    return style(fig, 420)


def build_zooms(t, full, w, top):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    fig = make_subplots(rows=1, cols=ZOOMS, horizontal_spacing=0.05,
                        subplot_titles=[f"zoom {m}: first 1/{2 ** m}, ×{1 / w ** m:g} taller"
                                        for m in range(1, ZOOMS + 1)])
    gaps = []
    for m in range(1, ZOOMS + 1):
        zoomed = takagi(t / 2 ** m, FULL_LEVELS, w)
        rescaled = (zoomed - zoom_ramp(t, m, w)) / w ** m
        gaps.append(float(np.abs(rescaled - full).max()))
        fig.add_trace(go.Scatter(x=r(t), y=r(full), mode="lines",
                                 line=dict(color=GRID, width=6), name="the whole curve",
                                 legendgroup="whole", showlegend=m == 1,
                                 hovertemplate="whole curve: %{y:.4f}<extra></extra>"),
                      row=1, col=m)
        fig.add_trace(go.Scatter(x=r(t), y=r(rescaled), mode="lines",
                                 line=dict(color=UPPER_COLOR, width=1.2),
                                 name="zoomed piece, ramp removed, scaled up",
                                 legendgroup="zoom", showlegend=m == 1,
                                 customdata=r(t / 2 ** m, 6),
                                 hovertemplate="zoomed piece at time %{customdata:.5f}: "
                                 "%{y:.4f}<extra></extra>"),
                      row=1, col=m)
        fig.update_xaxes(row=1, col=m, range=[0, 1], tickvals=[0, 1],
                         ticktext=["0", f"1/{2 ** m}"])
        fig.update_yaxes(row=1, col=m, range=[0, top], showticklabels=m == 1)
    for a in fig.layout.annotations:
        a.update(font=dict(size=13, color=INK))
    style(fig, 360, margin=dict(l=70, r=30, t=90, b=50))
    fig.update_layout(legend=dict(y=1.18))
    return fig, gaps


def main(argv=None):
    args = web_args(plot_takagi.parse_args(argv))
    n, w = args.levels, args.weight
    t = np.linspace(0, 1, POINTS)
    full = takagi(t, FULL_LEVELS, w)
    top = round(float(full.max()) * 1.08, 3)
    is_takagi = w == 0.5
    zooms, gaps = build_zooms(t, full, w, top)
    speeds = ", ".join(f"{2 ** k}×" for k in range(4))
    curve = "the Takagi curve, a fractal" if is_takagi else f"weight {w:g}"
    title = f"Strings an octave apart, each {weight_text(w)} as tall: {curve}"

    intro = f"""<div class="prose">
<h1>{title}</h1>
<p>A string plucked at its middle moves its middle in a triangle wave. Measure how far the
middle is from where it was plucked and one cycle gives a single tent: 0 at the start,
highest halfway, 0 again at the end. Each string added runs an octave higher, at double the
speed ({speeds} …), and {weight_text(w)} the height, so it puts smaller tents on every slope
of the ones before.</p>
<h2>Adding strings an octave apart</h2>
<p><b>Drag the slider</b> to add one string at a time. The shaded band is the newest
string's tents, sitting on top of the sum so far. Note names take string 1 as a guitar's
low E, for scale.</p>
</div>"""
    full_part = f"""<div class="prose">
<h2>{FULL_LEVELS} strings added: {"the Takagi (blancmange) curve" if is_takagi else f"weight {w:g}"}</h2>
<p>{"With every octave half as tall, the sum is the Takagi curve, also called the blancmange curve (Takagi, 1903): triangles inside triangles. In the limit it is continuous everywhere but has no slope anywhere: no point on it has a tangent. It is a fractal. Its highest points are 2/3, at t = 1/3 and 2/3." if is_takagi else f"Weight {w:g}. Weight 0.5 gives the Takagi curve; with every octave a quarter as tall (0.25) the tents fill in smoothly and the sum is the plain parabola 2t(1 − t). Anything above a quarter keeps the corners, and the curve gets rougher as the weight rises toward 1."}</p>
<p>The shaded strips are the pieces zoomed into below; click their legend entries to hide them.</p>
</div>"""
    rows = [[f"zoom {m}", f"the first 1/{2 ** m}", f"×{1 / w ** m:g}",
             "exactly (to rounding)" if g < 1e-9 else f"off by up to {g:.1g}"]
            for m, g in enumerate(gaps, start=1)]
    zoom_part = f"""<div class="prose">
<h2>Self-similar: every zoom is the whole curve again</h2>
<p>Take the curve's first 1/2, 1/4 or 1/8, rescale it to full width, take away a straight
ramp and scale it up: it lands exactly on the whole curve (grey). In symbols
T(t/2) = t/2 + T(t)/2 for t from 0 to 1, and zooming in again repeats it.</p></div>
{figure_html(zooms)}
{table_html(["", "piece", "scaled up", "matches the whole"], rows, numeric=(2,))}
<div class="prose">
<h2>How this relates to the power chord</h2>
<p>In the power chord chart, three strings at 2 : 3 : 4 give peaks that pile up where the
strings' cycles coincide: tallest at whole cycles, then halves, then thirds and quarters.
That is a few levels of the same nesting; the Takagi curve is what you get when the nesting
keeps going forever.</p>
<p class="note">Idealised: no real instrument has a string at every octave, each exactly
this much quieter, and real strings are damped and slightly stiff. The point is the shape a
stack of octaves heads toward.</p>
</div>"""
    return write_page(args, "Takagi curve", [
        intro, figure_html(build_stack(t, n, w, top)), full_part,
        figure_html(build_full(t, full, w, top)), zoom_part])


if __name__ == "__main__":
    main()
