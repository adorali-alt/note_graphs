# note_graphs

Charts comparing just intonation with equal temperament, and why some intervals sound
rough.

## Layout

```
generators/   one script per chart (run as modules, see below)
  plot_circle.py       octave circle: just vs equal temperament
  plot_repeat.py       how quickly two notes' waves line up again (intervals and chords)
  plot_beating.py      why intervals sound rough: the ear's auditory filters
  plot_harmonics.py    harmonic roughness, harmonic by harmonic, register by register
  plot_string.py       animated plucked string: its modes (harmonics) and their sum (GIF)
  plot_power_chord.py  animated power chord on three strings: shared harmonics (GIF)
  plot_takagi.py       strings stacked an octave apart, each half as tall: the Takagi fractal
  plot_intervals.py    terminal bar chart (standard library only)
  plot_numberline.py   terminal number line (standard library only)
helpers/      shared code the generators import
  interval_data.py     the intervals, chords and shared defaults (edit ratios here)
  hearing.py           the hearing model: ERB filter widths, roughness, zones
  waveforms.py         how waves line up: repeats, near misses, flips, envelope
  notes.py             note names and ordinals
  strings.py           an ideal plucked string: mode shapes and pluck amplitudes
  chart_style.py       colours and axis styling shared by every chart
  cli.py               -o/-d/--show options, interval keys, saving or showing a figure
plots/        generated PNGs (and the animated GIFs)
run_all.py    regenerate every chart
install_deps.py, requirements.txt   install matplotlib if it's missing
```

## Running

From the repository root:

```
python3 install_deps.py                  # once, if matplotlib isn't installed
python3 run_all.py                       # every chart, saved in plots/
python3 -m generators.plot_beating       # one chart
python3 -m generators.plot_harmonics -i P5 --show
```

Add `--help` to any generator for its options.

## Reference

https://web.archive.org/web/20231127155251/https://pages.mtu.edu/~suits/scales.html
