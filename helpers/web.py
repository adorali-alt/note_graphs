"""Shared plumbing for the interactive (Plotly) versions of the charts.

Each web generator reuses its matplotlib twin's options (parse_args) and numbers, and
writes one HTML page: a title, a few paragraphs, one or more Plotly figures and
sometimes a table. The words that the PNGs draw in small type inside the image go on
the page instead (prose, tables) or into hover text, and every legend entry can be
clicked to hide or show what it names.

A web generator does:

    def main(argv=None):
        args = web_args(twin.parse_args(argv))
        fig = ...
        return write_page(args, "Title", [intro_html, figure_html(fig), more_html])

Plotly itself loads from its CDN, so the pages need an internet connection to draw.
"""
import html
import webbrowser
from pathlib import Path

from helpers.chart_style import GRID, INK, INK_2, ROUGH_RAMP
from helpers.cli import output_path

FONT = "system-ui, -apple-system, 'Segoe UI', sans-serif"
CONFIG = dict(displaylogo=False, responsive=True,
              modeBarButtonsToRemove=["select2d", "lasso2d", "autoScale2d"])

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<script src="https://cdn.plot.ly/plotly-{plotly_version}.min.js" charset="utf-8"></script>
<style>
  :root {{ color-scheme: light; }}
  body {{ margin: 0 auto; max-width: 78rem; padding: 1.5rem 1rem 3rem; background: #fff;
         color: {ink}; font: 16px/1.55 {font}; }}
  .prose {{ max-width: 46rem; }}
  h1 {{ margin: 0 0 .5rem; line-height: 1.25; }}
  h2 {{ margin-top: 2.4rem; font-size: 1.2rem; }}
  h3 {{ margin-top: 1.6rem; font-size: 1.02rem; }}
  p, li {{ color: #333; }}
  li {{ margin: .3rem 0; }}
  .note {{ color: {ink2}; font-size: .92rem; }}
  .faint {{ color: {ink2}; opacity: .6; }}
  .chart {{ overflow-x: auto; margin: .5rem 0 1rem; }}
  .swatch {{ display: inline-block; width: .9em; height: .9em; border-radius: 2px;
            vertical-align: -.1em; margin-right: .35em; border: 1px solid #ccc; }}
  table {{ border-collapse: collapse; font-size: .92rem; margin: .5rem 0 1rem; }}
  th, td {{ padding: .3rem .8rem; text-align: left; border-bottom: 1px solid #e6e6e6; }}
  td.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  tr.section > * {{ border-top: 2px solid {ink2}; }}
  a {{ color: #0b62c4; }}
</style>
</head>
<body>
<p><a href="../index.html">← all charts</a></p>
{body}
</body>
</html>
"""


def web_args(args):
    """Turn a matplotlib generator's parsed args into a web page's: the same options,
    but the default file name ends in .html instead of .png."""
    args.filename = str(Path(args.filename).with_suffix(".html"))
    return args


def rgb(color):
    """A matplotlib-style (r, g, b) tuple of 0-1 floats as a CSS colour."""
    return "rgb({}, {}, {})".format(*(round(255 * c) for c in color[:3]))


def ramp(x, stops=ROUGH_RAMP):
    """The colour a fraction x (0 to 1) along a list of hex colour stops, as CSS. The
    same colours as chart_style.rough_cmap, without needing matplotlib.

    >>> ramp(0), ramp(1)
    ('rgb(251, 227, 220)', 'rgb(122, 21, 21)')
    """
    x = min(max(x, 0.0), 1.0) * (len(stops) - 1)
    k = min(int(x), len(stops) - 2)
    a, b = (tuple(int(s[i:i + 2], 16) for i in (1, 3, 5)) for s in stops[k:k + 2])
    f = x - k
    return "rgb({}, {}, {})".format(*(round(p + (q - p) * f) for p, q in zip(a, b)))


def style(fig, height, legend=True, margin=None):
    """The house look for a Plotly figure: white, light grid, legend across the top."""
    fig.update_layout(
        height=height, template="plotly_white", hovermode="closest",
        font=dict(family=FONT, color=INK, size=12),
        margin=margin or dict(l=70, r=30, t=50, b=60),
        hoverlabel=dict(font=dict(family=FONT)),
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, font=dict(size=12),
                    itemclick="toggle", itemdoubleclick="toggleothers"),
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False, title_font=dict(size=12, color=INK_2),
                     tickfont=dict(color=INK_2))
    fig.update_yaxes(gridcolor=GRID, zeroline=False, title_font=dict(size=12, color=INK_2),
                     tickfont=dict(color=INK_2))
    return fig


def legend_swatch(fig, name, color, group=None, symbol="square", rank=1000, edge=GRID,
                  row=None, col=None):
    """A legend-only entry (a marker with no data on screen), for things drawn as shapes
    or fills that should still be explained in the legend."""
    import plotly.graph_objects as go
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name=name,
                             marker=dict(symbol=symbol, size=13, color=color,
                                         line=dict(color=edge, width=1.5)),
                             legendgroup=group or name, legendrank=rank, hoverinfo="skip"),
                  row=row, col=col)


def figure_html(fig):
    """A figure as an HTML fragment, without Plotly itself (the page loads it once)."""
    return ("<div class='chart'>"
            + fig.to_html(full_html=False, include_plotlyjs=False, config=CONFIG)
            + "</div>")


def table_html(header, rows, numeric=(), section_before=None):
    """An HTML table. `rows` are lists of cells (HTML, already escaped where needed);
    columns whose index is in `numeric` are right-aligned; the row at index
    `section_before` gets a rule above it."""
    head = "".join(f"<th>{h}</th>" for h in header)
    body = []
    for i, row in enumerate(rows):
        cls = " class='section'" if i == section_before else ""
        cells = "".join(
            (f"<th>{c}</th>" if k == 0 else
             f"<td class='num'>{c}</td>" if k in numeric else f"<td>{c}</td>")
            for k, c in enumerate(row))
        body.append(f"<tr{cls}>{cells}</tr>")
    return f"<table><tr>{head}</tr>{''.join(body)}</table>"


def faint(text, is_faint=True):
    return f"<span class='faint'>{text}</span>" if is_faint else text


def swatch(color):
    return f"<span class='swatch' style='background: {color}'></span>"


def esc(text):
    return html.escape(str(text))


def write_page(args, title, parts):
    """Write the page made of HTML `parts` (strings, in order) and open it with --show.
    Returns the path written."""
    from plotly.offline import get_plotlyjs_version
    page = PAGE.format(title=esc(title), body="\n".join(parts), ink=INK, ink2=INK_2,
                       font=FONT, plotly_version=get_plotlyjs_version())
    out = output_path(args)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")
    if args.show:
        webbrowser.open(out.resolve().as_uri())
    else:
        print(f"saved {out}")
    return out
