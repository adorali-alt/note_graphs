#!/usr/bin/env python3
"""The harmonic roughness chart (plot_harmonics.py) as an interactive web page, with Plotly.

Same grid: one row per register, one strip per harmonic, each strip shaded with the
four hearing zones at that pair's pitch and a dot where the upper note's nearest
harmonic lands. The note names, Hz differences and ERB numbers that the PNG prints in
every strip move into hover text; the totals and the fundamentals' share go in a table.

Run with --help for the options (the same as plot_harmonics', so --level, --equal and
-r work here too). Requires plotly.
"""
from generators import plot_harmonics
from generators.plot_harmonics import X_MAX, reference_scale, register_row
from helpers.chart_style import GRID, INK, INK_2, ZONE_FILL
from helpers.hearing import ROUGHNESS_UNIT, zone_of, zones_at
from helpers.interval_data import BASE_HZ, INTERVALS_BY_KEY
from helpers.notes import note_name, ordinal
from helpers.web import (esc, figure_html, legend_swatch, ramp, style, swatch, table_html,
                         web_args, write_page)


def harmonic_color(k, n):
    """The bar colour for pairs whose higher harmonic is the (k+1)-th, as in the PNG."""
    return ramp(0.15 + 0.85 * k / max(n - 1, 1))


def build_figure(rows, n, scale, name):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    n_rows = len(rows)
    titles = [("1st harmonic (itself)" if i == 1 else f"{ordinal(i)} harmonic")
              for i in range(1, n + 1)] + ["total roughness, by harmonic"]
    fig = make_subplots(rows=n_rows, cols=n + 1, column_widths=[1] * n + [max(1.6, 0.3 * n)],
                        horizontal_spacing=0.012, vertical_spacing=0.06,
                        subplot_titles=titles + [""] * ((n + 1) * (n_rows - 1)))
    for a in fig.layout.annotations:
        a.update(font=dict(size=12, color=INK))

    for row_i, r in enumerate(rows, start=1):
        base = r["base"]
        for i in range(1, n + 1):
            pair = r["nearest"][i - 1]
            lower_hz = min(pair.i * pair.f1, pair.j * pair.f2)
            for zone in zones_at(lower_hz):
                fig.add_vrect(x0=zone.low, x1=min(zone.high, X_MAX), row=row_i, col=i,
                              fillcolor=ZONE_FILL[zone.name], line_width=0, layer="below")
            low_note, high_note = note_name(i * pair.f1), note_name(pair.j * pair.f2)
            partner = "" if pair.j == i else f" (upper note's {ordinal(pair.j)} harmonic)"
            if pair.locked:
                text = (f"<b>{low_note}</b>: base note's {ordinal(i)} harmonic and upper "
                        f"note's {ordinal(pair.j)}<br>locked: the same frequency, no beating")
                marker = dict(color="white", line=dict(color=INK, width=1.5))
                x = 0.04
            else:
                zone = zone_of(i * pair.f1, pair.j * pair.f2).name
                text = (f"<b>{low_note} vs {high_note}</b>{partner}<br>"
                        f"{pair.hz_apart:.1f} Hz apart = {pair.bands:.2f} ERB<br>"
                        f"zone: {zone}<br>roughness {pair.roughness:.2f} as equally loud "
                        f"pure tones; strength {pair.strength:.2f}")
                marker = dict(color=ramp(pair.roughness), line=dict(color=INK, width=0.8))
                x = min(pair.bands, X_MAX * 0.97)
            fig.add_trace(go.Scatter(
                x=[x], y=[0.5], mode="markers", text=[text], cliponaxis=False,
                hovertemplate="%{text}<extra></extra>",
                marker=dict(size=9 + 17 * pair.strength, **marker),
                name="harmonic pair (darker = rougher, bigger = louder)", legendgroup="dot",
                showlegend=row_i == 1 and i == 1, legendrank=10), row=row_i, col=i)
            fig.update_xaxes(row=row_i, col=i, range=[0, X_MAX], dtick=1, showgrid=False,
                             showticklabels=row_i == n_rows, fixedrange=True,
                             showline=True, mirror=True, linecolor=GRID)
            fig.update_yaxes(row=row_i, col=i, range=[0, 1], fixedrange=True,
                             showgrid=False, showline=True, mirror=True, linecolor=GRID, tickvals=[0.5] if i == 1 else [],
                             ticktext=[f"<b>on {note_name(base)}</b><br>{base:g} Hz "]
                             if i == 1 else [],
                             tickfont=dict(size=12, color=INK))

        left = 0
        for k, c in enumerate(r["by_harmonic"]):
            share = c / r["total"] if r["total"] else 0
            fig.add_trace(go.Bar(
                x=[c], y=[0], base=[left], orientation="h", width=0.5,
                marker=dict(color=harmonic_color(k, n), line=dict(color="white", width=1)),
                name=f"from pairs up to the {ordinal(k + 1)} harmonic", showlegend=False,
                hovertemplate=f"pairs whose higher harmonic is the {ordinal(k + 1)}: "
                f"{c:.3f} ({share:.0%} of {r['total']:.2f})<extra></extra>"),
                row=row_i, col=n + 1)
            left += c
        fig.update_xaxes(row=row_i, col=n + 1, range=[0, scale * 1.03], fixedrange=True,
                         showticklabels=row_i == n_rows, gridcolor=GRID)
        fig.update_yaxes(row=row_i, col=n + 1, range=[-0.6, 0.6], visible=False,
                         fixedrange=True)

    for i in range(1, n + 1):
        fig.update_xaxes(row=n_rows, col=i, title_text="ERB apart" if i == 1 else None)
    fig.update_xaxes(row=n_rows, col=n + 1, title_text="total roughness")
    for z in zones_at(BASE_HZ):
        legend_swatch(fig, f"{z.name}: {z.heard_as}", ZONE_FILL[z.name], group=z.name,
                      rank=1, row=1, col=1)
    style(fig, 150 * n_rows + 170, margin=dict(l=90, r=20, t=110, b=60))
    fig.update_layout(barmode="overlay", legend=dict(y=1.0 + 95 / (150 * n_rows + 30)))
    return fig


def main(argv=None):
    args = web_args(plot_harmonics.parse_args(argv))
    iv = INTERVALS_BY_KEY[args.interval]
    ratio = iv.equal if args.equal else float(iv.just)
    n = args.harmonics
    tuning = "equal temperament" if args.equal else f"just intonation, {iv.just}"
    rows = [register_row(base, ratio, n, args.level) for base in args.registers]
    scale = max(reference_scale(n, args.level), max(r["total"] for r in rows))
    weighting = "" if args.level is None else f", loudness-weighted at {args.level:g} dB"
    title = f"Harmonic roughness: {iv.name} ({tuning}), {n} harmonics per note{weighting}"

    zones = "".join(f"<li>{swatch(ZONE_FILL[z.name])}<b>{z.name}</b>: {z.heard_as}. "
                    f"{esc(z.channels[0].upper() + z.channels[1:])}.</li>"
                    for z in zones_at(BASE_HZ))
    intro = f"""<div class="prose">
<h1>{esc(title)}</h1>
<p>A real note is a stack of harmonics: the note itself plus quieter copies at 2×, 3×,
4× … its frequency. A harmonic of one note is rough against a harmonic of the other when
the two share one of the ear's channels. Higher harmonics are further apart in Hz, but the
ear's filters also widen at high pitches, so where each pair lands depends on the
register.</p>
<p>One row per register, one strip per harmonic of the base note. The dot marks where the
upper note's nearest harmonic lands, measured in ERBs (auditory filter widths); the strip
is shaded with the four zones as they fall at that pair's own pitch, so the edges move
from strip to strip. <b>Hover</b> over a dot for the two notes, how far apart they are
and how rough they sound. Read down a column to compare one harmonic across registers,
along a row to see the harmonics spread apart.</p>
<ul>{zones}</ul>
</div>"""
    header = ["register", "total roughness", "1st (the fundamentals)"] + [
        f"{ordinal(k)}" for k in range(2, n + 1)]
    table_rows = []
    for r in rows:
        total = r["total"]
        shares = [c / total if total else 0 for c in r["by_harmonic"]]
        table_rows.append([f"{note_name(r['base'])}, {r['base']:g} Hz", f"{total:.2f}"]
                          + [f"{s:.0%}" for s in shares])
    after = f"""<div class="prose">
<h2>Where each row's roughness comes from</h2>
<p>The bars on the right split each row's total roughness by harmonic: how much comes from
pairs whose higher harmonic is the 1st (the fundamentals), the 2nd, and so on, from
{swatch(harmonic_color(0, n))}light to {swatch(harmonic_color(n - 1, n))}dark. They count
every pair of harmonics, not only the nearest ones shown as dots. The bar scale is the
largest total any interval reaches from A1 to A6 with the same settings
({ROUGHNESS_UNIT}), so the bars on different intervals' pages compare directly.</p>
</div>
{table_html(header, table_rows, numeric=tuple(range(1, n + 2)))}
<div class="prose"><p class="note">
{"Model limits (helpers/hearing.py): loudness is ignored, so low notes count as loud as high ones; harmonic n is at strength 1/n and each pair counts as loud as its quieter harmonic (Sethares). Below about 125 Hz the roughness curve is extrapolated." if args.level is None else
 f"Weighted by loudness: each harmonic counted by how loud it sounds (ISO 226), fundamentals at {args.level:g} dB SPL. The ear is less sensitive low down, so low pairs count for less; compare with other loudness-weighted pages, not the unweighted ones. Below about 125 Hz the roughness curve is extrapolated."}
Note names are the nearest equal-tempered notes to each harmonic.</p></div>"""
    return write_page(args, f"Harmonic roughness: {iv.name}", [
        intro, figure_html(build_figure(rows, n, scale, iv.name)), after])


if __name__ == "__main__":
    main()
