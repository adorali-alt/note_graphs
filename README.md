# note_graphs

Charts comparing just intonation with equal temperament, and why some intervals sound
rough.

## Layout

```
generators/   one script per chart (run as modules, see below)
  plot_circle.py       octave circle: just vs equal temperament
  plot_repeat.py       how quickly two notes' waves line up again (intervals and chords)
  plot_pickup_web.py   what one pickup hears from a chord as each string's harmonics are
                       added, with a slider: string displacement, pickup output, spectrum
  plot_*_web.py        each still chart again as an interactive web page (Plotly): hover
                       for numbers, click the legend to hide or show lines. Same options
                       as its twin; writes plots/<same name>.html
  plot_beating.py      why intervals sound rough: the ear's auditory filters
                       (--level DB weights harmonics by loudness, here and in
                       plot_harmonics.py and plot_power_chord.py)
  plot_harmonics.py    harmonic roughness, harmonic by harmonic, register by register
  plot_string.py       animated plucked string: its modes (harmonics) and their sum (GIF)
  plot_power_chord.py  animated power chord on three strings: shared harmonics (GIF);
                       --third adds the major third (2 : 3 : 4 : 5), --minor the
                       minor third (10 : 15 : 20 : 24); --chord picks others too:
                       minor-add-b9, diminished, diminished-7th
  plot_takagi.py       strings stacked an octave apart, each half as tall: the Takagi fractal
  plot_intervals.py    terminal bar chart (standard library only)
  plot_numberline.py   terminal number line (standard library only)
helpers/      shared code the generators import
  interval_data.py     the intervals, chords and shared defaults (edit ratios here)
  hearing.py           the hearing model: ERB filter widths, roughness, zones
  loudness.py          ISO 226 equal-loudness contours: how loud each harmonic sounds
  waveforms.py         how waves line up: repeats, near misses, flips, envelope
  notes.py             note names and ordinals
  strings.py           an ideal plucked string: mode shapes and pluck amplitudes
  chart_style.py       colours and axis styling shared by every chart
  cli.py               -o/-d/--show options, interval keys, saving or showing a figure
  web.py               the interactive pages' shared template, styling and tables
plots/        generated PNGs, the animated GIFs and the interactive HTML page
tests/        unit tests, doctests and chart smoke tests (see below)
run_all.py    regenerate every chart
install_deps.py, requirements.txt   install matplotlib if it's missing
```

## Running

From the repository root:

```
python3 install_deps.py                  # once, if matplotlib or plotly isn't installed
python3 run_all.py                       # every chart and page, saved in plots/
python3 -m generators.plot_beating       # one chart
python3 -m generators.plot_harmonics -i P5 --show
python3 -m generators.plot_harmonics_web P5 --show   # the same, as a page in your browser
```

Add `--help` to any generator for its options.

## Tests

From the repository root, with the standard library's unittest (no extra install):

```
python3 -m unittest                      # everything, about a minute (renders charts)
NOTE_GRAPHS_FAST=1 python3 -m unittest   # skip chart rendering: under a second
python3 -m unittest tests.test_hearing   # one file
```

`tests/test_doctests.py` runs every docstring example in `helpers/` and `generators/`.
To look at a chart after a change, `python3 -m tests.preview_frames plot_power_chord
--third` renders it into `tests/_previews/` (ignored by git), with a few frames of an
animation saved as PNGs.

## Reference

https://web.archive.org/web/20231127155251/https://pages.mtu.edu/~suits/scales.html
