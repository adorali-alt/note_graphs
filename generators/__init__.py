"""Chart generators, one script per chart. Run each from the repository root as a module:

    python3 -m generators.plot_circle       # octave circle, just vs equal temperament
    python3 -m generators.plot_repeat       # how quickly two notes' waves line up again
    python3 -m generators.plot_beating      # why intervals sound rough: the ear's auditory filters
    python3 -m generators.plot_harmonics    # harmonic roughness, harmonic by harmonic
    python3 -m generators.plot_string       # animated plucked string: its modes and their sum
    python3 -m generators.plot_power_chord  # animated power chord on three strings (--third: major)
    python3 -m generators.plot_takagi       # strings stacked in octaves: the Takagi fractal
    python3 -m generators.plot_intervals    # terminal bar chart (no matplotlib needed)
    python3 -m generators.plot_numberline   # terminal number line (no matplotlib needed)

Add --help to any of them for its options. run_all.py regenerates every PNG chart and GIF.
"""
