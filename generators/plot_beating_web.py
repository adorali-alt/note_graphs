#!/usr/bin/env python3
"""The beating chart (plot_beating.py) as an interactive web page, with Plotly.

Same four panels, each now its own figure with its explanation beside it instead of
small type inside the image:
  1. how rough two pure tones sound against how far apart they are, in ERBs;
  2. which intervals are rough at each pitch (the zones, with pitch across);
  3. each interval's roughness as it moves up the keyboard;
  4. every interval's close harmonic pairs, in just intonation and equal temperament,
     with the totals as bars and the locked pairs in a table.
Hover for the numbers; click a legend entry to hide or show it.

Run with --help for the options (the same as plot_beating's, so --level and --base work
here too). Requires plotly.
"""
import math

from generators import plot_beating
from generators.plot_beating import (BAND_Y_MAX, BAND_Y_MIN, PITCH_MAX, PITCH_MIN,
                                     REGISTER_LINES, X_MAX, close_pairs, semitones_above,
                                     zone_edge)
from helpers.chart_style import EQUAL_COLOR, GRID, INK, INK_2, JUST_COLOR, ZONE_FILL
from helpers.hearing import (COINCIDENT_HZ, MEASURED_FROM_HZ, ROUGHNESS_UNIT,
                             band_separation, erb, hz_for_bands, roughest_hz, roughness,
                             total_roughness, zones_at)
from helpers.interval_data import INTERVALS, INTERVALS_BY_KEY, simplest_first
from helpers.notes import note_name
from helpers.web import (esc, figure_html, legend_swatch, style, swatch, table_html,
                         web_args, write_page)

EXTRAPOLATED = "rgba(120, 120, 120, 0.13)"
INTERVAL_TICKS = [(1, "m2"), (2, "M2"), (3, "m3"), (4, "M3"), (5, "P4"), (7, "P5"),
                  (12, "octave")]


def octave_ticks(lo, hi, with_hz=True):
    ticks = [lo * 2 ** k for k in range(round(math.log2(hi / lo)) + 1)]
    return dict(tickvals=ticks, ticktext=[f"{note_name(f)}<br>{f:g} Hz" if with_hz
                                          else note_name(f) for f in ticks])


def r(values, digits=4):
    return [round(v, digits) for v in values]


def separation_figure(base):
    """Panel 1: roughness of two pure tones against their separation in ERBs."""
    import plotly.graph_objects as go
    fig = go.Figure()
    zones = zones_at(base)
    for zone in zones:
        fig.add_vrect(x0=zone.low, x1=min(zone.high, X_MAX), fillcolor=ZONE_FILL[zone.name],
                      line_width=0, layer="below")
        legend_swatch(fig, zone.name, ZONE_FILL[zone.name], rank=20)
    xs = [X_MAX * k / 300 for k in range(301)]
    for f in (55, 880):
        if abs(math.log2(f / base)) > 0.5:
            ys = [roughness(f, f + hz_for_bands(f, x)) for x in xs]
            fig.add_trace(go.Scatter(
                x=r(xs), y=r(ys), mode="lines", name=f"at {note_name(f)} ({f:g} Hz)",
                line=dict(color=INK_2, width=1.5, dash="dot"), legendrank=5,
                hovertemplate=f"at {note_name(f)}: %{{x:.2f}} ERB apart, roughness "
                "%{y:.2f}<extra></extra>"))
    ys = [roughness(base, base + hz_for_bands(base, x)) for x in xs]
    hz = [hz_for_bands(base, x) for x in xs]
    fig.add_trace(go.Scatter(
        x=r(xs), y=r(ys), mode="lines", fill="tozeroy", fillcolor="rgba(25, 25, 25, 0.07)",
        line=dict(color=INK, width=2.5), name=f"at {note_name(base)} ({base:g} Hz)",
        customdata=r(hz, 1), legendrank=1,
        hovertemplate="%{x:.2f} ERB = %{customdata} Hz apart<br>roughness %{y:.2f}"
        "<extra></extra>"))
    peak_hz = roughest_hz(base)
    peak = band_separation(base, base + peak_hz)
    fig.add_trace(go.Scatter(x=[peak], y=[1], mode="markers", name="roughest spacing",
                             marker=dict(color=INK, size=9), legendrank=2,
                             hovertemplate=f"roughest at {note_name(base)}: {peak:.2f} ERB "
                             f"({peak_hz:.0f} Hz) apart<extra></extra>"))
    fig.update_xaxes(range=[0, X_MAX], title_text="how far apart the two tones are, in ERBs "
                     "(auditory filter widths)")
    fig.update_yaxes(range=[0, 1.08], tickvals=[0, 0.5, 1], ticktext=["0", "", "max"],
                     title_text="roughness")
    return style(fig, 420)


def pitch_figure(base):
    """Panel 2: which intervals are rough at each pitch."""
    import plotly.graph_objects as go
    fig = go.Figure()
    fs = [55 * 2 ** (k / 40) for k in range(6 * 40 + 1)]
    zones_by_pitch = [zones_at(f) for f in fs]
    for k, zone in enumerate(zones_by_pitch[0]):
        lows = [zone_edge(f, zs[k].hz_low) for f, zs in zip(fs, zones_by_pitch)]
        highs = [zone_edge(f, zs[k].hz_high) for f, zs in zip(fs, zones_by_pitch)]
        fig.add_trace(go.Scatter(
            x=r(fs + fs[::-1], 2), y=r(lows + highs[::-1]), fill="toself", mode="lines",
            fillcolor=ZONE_FILL[zone.name], line=dict(color=INK_2, width=0.8),
            name=zone.name, legendrank=20 + k, hoveron="fills",
            hovertemplate=f"{zone.name}: {esc(zone.heard_as)}<extra></extra>"))
    fig.add_vrect(x0=55, x1=MEASURED_FROM_HZ, fillcolor=EXTRAPOLATED, line_width=0,
                  layer="above")
    legend_swatch(fig, f"extrapolated (below {MEASURED_FROM_HZ} Hz)", EXTRAPOLATED, rank=40)
    for label, ys, dash, width in (
            ("one ERB: one filter width", [semitones_above(f, erb(f)) for f in fs], "dashdot",
             1.2),
            ("roughest interval", [semitones_above(f, roughest_hz(f)) for f in fs], "dash",
             1.6)):
        fig.add_trace(go.Scatter(
            x=r(fs, 2), y=r(ys), mode="lines", name=label, line=dict(color=INK, width=width,
                                                                    dash=dash),
            legendrank=10, customdata=[note_name(f) for f in fs],
            hovertemplate=f"{label} above %{{customdata}}: %{{y:.2f}} semitones"
            "<extra></extra>"))
    fig.add_vline(x=base, line=dict(color=INK_2, width=1, dash="dot"))
    fig.update_xaxes(type="log", range=[math.log10(55), math.log10(3520)],
                     title_text="pitch of the lower note", **octave_ticks(55, 3520, False))
    fig.update_yaxes(type="log", range=[math.log10(BAND_Y_MIN), math.log10(BAND_Y_MAX)],
                     tickvals=[st for st, _ in INTERVAL_TICKS],
                     ticktext=[name for _, name in INTERVAL_TICKS],
                     title_text="interval above it")
    return style(fig, 520)


def register_figure(base, harmonics, level):
    """Panel 3: each interval's total roughness as it moves up the keyboard."""
    import plotly.graph_objects as go
    fig = go.Figure()
    pitches = [PITCH_MIN * 2 ** (k / 24) for k in range(5 * 24 + 1)]
    top = 0
    for key, color in REGISTER_LINES:
        iv = INTERVALS_BY_KEY[key]
        vals = [total_roughness(f, f * float(iv.just), harmonics, level=level) for f in pitches]
        top = max(top, max(vals))
        fig.add_trace(go.Scatter(
            x=r(pitches, 2), y=r(vals), mode="lines", line=dict(color=color, width=2.5),
            name=f"{key}: {iv.name.lower()}", customdata=[note_name(f) for f in pitches],
            hovertemplate=f"{iv.name} on %{{customdata}} (%{{x:.0f}} Hz): roughness "
            "%{y:.2f}<extra></extra>"))
    fig.add_vrect(x0=PITCH_MIN, x1=MEASURED_FROM_HZ, fillcolor=EXTRAPOLATED, line_width=0,
                  layer="below")
    legend_swatch(fig, "extrapolated", EXTRAPOLATED, rank=2000)
    fig.add_vline(x=base, line=dict(color=INK_2, width=1, dash="dot"))
    fig.update_xaxes(type="log", range=[math.log10(PITCH_MIN), math.log10(PITCH_MAX)],
                     title_text="base note (the upper note moves with it), just intonation",
                     **octave_ticks(PITCH_MIN, PITCH_MAX))
    fig.update_yaxes(range=[0, top * 1.08], title_text="total roughness")
    return style(fig, 480), top


def dot_size(loud):
    return 6 + 13 * min(loud, 1.2)


def pairs_figure(rows, base, harmonics, scale):
    """Panel 4: each interval's close harmonic pairs, and the totals as bars."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    fig = make_subplots(rows=1, cols=2, column_widths=[0.74, 0.26], shared_yaxes=True,
                        horizontal_spacing=0.02,
                        subplot_titles=["close harmonic pairs", "total roughness"])
    for a in fig.layout.annotations:
        a.update(font=dict(size=13, color=INK), x=a.x - 0.0, xanchor="center")
    for kind, dy, color, label in (("just", -0.17, JUST_COLOR, "just intonation"),
                                   ("equal", 0.17, EQUAL_COLOR, "equal temperament")):
        xs, ys, sizes, edges, widths, texts = [], [], [], [], [], []
        for i, row in enumerate(rows):
            merged = {}
            for bands, loud, hz, rough in row[kind]:
                if hz > COINCIDENT_HZ:
                    key = round(bands, 4)
                    old = merged.get(key, (0, False, hz))
                    merged[key] = (old[0] + loud, old[1] or rough, hz)
            for bands, (loud, rough, hz) in sorted(merged.items()):
                xs.append(min(bands, X_MAX * 0.995))
                ys.append(i + dy)
                sizes.append(dot_size(loud))
                edges.append(INK if rough else "white")
                widths.append(2 if rough else 1)
                texts.append(f"<b>{esc(row['name'])}</b>, {label}<br>{bands:.2f} ERB = "
                             f"{hz:.1f} Hz apart<br>strength {loud:.2f}"
                             + ("<br><b>rough at its own pitch</b>" if rough else ""))
        fig.add_trace(go.Scatter(
            x=xs, y=ys, mode="markers", name=label, legendgroup=kind, text=texts,
            hovertemplate="%{text}<extra></extra>",
            marker=dict(color=color, size=sizes, line=dict(color=edges, width=widths))),
            row=1, col=1)
        totals = [row[f"rough_{kind}"] for row in rows]
        fig.add_trace(go.Bar(
            x=totals, y=[i + dy for i in range(len(rows))], orientation="h", width=0.3,
            marker_color=color, name=label, legendgroup=kind, showlegend=False,
            customdata=[row["name"] for row in rows],
            hovertemplate=f"%{{customdata}}, {label}: total roughness %{{x:.2f}}"
                          "<extra></extra>"),
            row=1, col=2)
    legend_swatch(fig, "dark ring: rough at its own pitch", "white", symbol="circle",
                  edge=INK, rank=2000, row=1, col=1)
    fig.update_xaxes(row=1, col=1, range=[-0.06, X_MAX], title_text="how far apart two harmonics "
                     f"are, in ERBs (past {X_MAX:g} at the right edge)")
    fig.update_xaxes(row=1, col=2, range=[0, scale * 1.05], title_text="total roughness")
    fig.update_yaxes(row=1, col=1, range=[len(rows) - 0.5, -0.5],
                     tickvals=list(range(len(rows))),
                     ticktext=[f"<b>{row['key']}</b> {row['text']}" for row in rows],
                     tickfont=dict(size=12, color=INK), showgrid=False)
    for i in range(len(rows) - 1):
        fig.add_hline(y=i + 0.5, line=dict(color=GRID, width=1), row=1, col="all")
    style(fig, 46 * len(rows) + 170, margin=dict(l=90, r=30, t=90, b=60))
    fig.update_layout(legend=dict(y=1.08))
    return fig


def main(argv=None):
    args = web_args(plot_beating.parse_args(argv))
    f1, n, level = args.base, args.harmonics, args.level
    rows = [{
        "key": iv.key, "name": iv.name, "text": iv.text,
        "just": close_pairs(f1, f1 * float(iv.just), n, level),
        "equal": close_pairs(f1, f1 * iv.equal, n, level),
        "rough_just": total_roughness(f1, f1 * float(iv.just), n, level=level),
        "rough_equal": total_roughness(f1, f1 * iv.equal, n, level=level),
    } for iv in simplest_first(INTERVALS[1:])]
    register_fig, sweep_top = register_figure(f1, n, level)
    scale = max([sweep_top] + [max(row["rough_just"], row["rough_equal"]) for row in rows])
    base = f"{note_name(f1)} ({f1:g} Hz)"
    weighted = "" if level is None else f" (loudness-weighted at {level:g} dB)"

    zones = "".join(f"<li>{swatch(ZONE_FILL[z.name])}<b>{z.name}</b>: {z.heard_as}. "
                    f"{esc(z.channels[0].upper() + z.channels[1:])}.</li>"
                    for z in zones_at(f1))
    intro = f"""<div class="prose">
<h1>Why some intervals sound rough: the ear's auditory filters{weighted}</h1>
<p>The inner ear sorts sound into overlapping frequency channels (auditory filters). Two
tones in the same channel move the same patch of the ear, so it hears one tone that swells
and fades. How that sounds depends on how far apart the tones are. A channel (one ERB) is
about 31 Hz wide at A1 and 48 Hz at A3, widening to roughly 11% of the frequency higher up,
so the same interval sounds rougher low down and cleaner up high.</p>
<p><b>Hover</b> over any line, dot or bar for its numbers; <b>click</b> a legend entry to
hide or show it.</p>
<h2>1. How rough two pure tones sound, by how far apart they are</h2>
<p>One principle, four results. Each channel hears only the sum of what falls in its band;
how far apart two tones are decides what that sum sounds like. The zones and the bold curve
are for {base}; the dotted curves show the peak moving with pitch.</p>
<ul>{zones}</ul>
</div>"""
    pitch = f"""<div class="prose">
<h2>2. Which intervals are rough at each pitch (pure tones)</h2>
<p>The same zones with pitch across and interval up: pick a pitch, read up. An interval
in the pink zones sounds rough there. The zones shrink (in semitones) as pitch rises,
because a filter is a smaller share of a higher note. The dash-dot line is one filter
width, for reference; the dashed line is the roughest interval at each pitch. Shaded grey:
below {MEASURED_FROM_HZ} Hz (about {note_name(MEASURED_FROM_HZ)}), where no measurements
exist and the curves are extrapolated. The dotted line is the base note, {base}.</p>
</div>"""
    low_note = ("Low down, the ear's filters are wide in musical terms, so thirds and fourths "
                "turn rough, and fifths too below about A2. Up high a filter is only a couple "
                "of semitones wide: wider intervals clean up, but the minor second stays "
                "inside it." if level is None else
                "Counting loudness, thirds, fourths and fifths still roughen going down but "
                "level off below about A2: the ear is less sensitive there, so the lowest "
                "harmonics count for less, and the minor second is roughest in the middle of "
                "the range, not at the bottom.")
    register = f"""<div class="prose">
<h2>3. Same interval, different register</h2>
<p>Each interval's total roughness (just intonation, {n} harmonic{'s' if n > 1 else ''} per
note) as the whole interval moves up the keyboard. {low_note} Below about 125 Hz the curves
are extrapolated, so the bottom octave is the least certain part. Scores are relative:
{ROUGHNESS_UNIT}.</p>
</div>"""
    pairs = f"""<div class="prose">
<h2>4. Each interval's close harmonic pairs, base note {base}</h2>
<p>For every interval, each harmonic of the upper note is paired with the nearest harmonic
of the base note, and the dot sits at how far apart the two are in ERBs: green for just
intonation, purple for equal temperament. Bigger dots are louder pairs. A dark ring means
the pair is rough at its own pitch: zone edges sit at fewer ERBs for higher harmonics, so a
single shading for the row would mislead. The bars are each interval's total roughness.
Rows run from the simplest ratio to the most complex.</p>
</div>"""
    table_rows = []
    for row in rows:
        locked = [sum(hz <= COINCIDENT_HZ for _, _, hz, _ in row[kind])
                  for kind in ("just", "equal")]
        table_rows.append([f"{esc(row['name'])} ({row['key']})", row["text"],
                           f"{row['rough_just']:.2f}", f"{row['rough_equal']:.2f}",
                           str(locked[0]) if locked[0] else "–",
                           str(locked[1]) if locked[1] else "–"])
    limits = ("Model limits (helpers/hearing.py): loudness is ignored, so low notes count as "
              "loud as high ones although the ear is less sensitive low down; harmonic n is "
              "at strength 1/n and each pair is weighted by its quieter harmonic (Sethares). "
              "Scores are relative, not in aspers." if level is None else
              f"Weighted by loudness: harmonic n at amplitude 1/n, each counted by how loud it "
              f"sounds (ISO 226), with fundamentals at {level:g} dB SPL; each pair is weighted "
              "by its quieter harmonic (Sethares). Scores are relative, not in aspers; compare "
              "with other pages at the same level.")
    table = f"""<div class="prose">
<h3>Totals and locked pairs</h3>
<p>Locked pairs are harmonics that land exactly on each other: no beating at all. Equal
temperament locks none except at the octave.</p></div>
{table_html(["interval", "ratio", "roughness, just", "roughness, equal", "locked, just",
             "locked, equal"], table_rows, numeric=(2, 3, 4, 5))}
<div class="prose"><p class="note">{limits}</p></div>"""
    return write_page(args, "Beating" + weighted, [
        intro, figure_html(separation_figure(f1)), pitch, figure_html(pitch_figure(f1)),
        register, figure_html(register_fig), pairs,
        figure_html(pairs_figure(rows, f1, n, scale)), table])


if __name__ == "__main__":
    main()
