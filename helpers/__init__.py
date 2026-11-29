"""Shared code for the chart generators.

    interval_data  the intervals and chords (just and equal-tempered ratios) and defaults
    hearing        the model of how the ear hears two tones: ERB filter widths, roughness, zones
    loudness       ISO 226 equal-loudness contours: how loud each harmonic sounds
    waveforms      how notes' waves line up: repeats, near misses, flips, envelope
    notes          note names and ordinals for labels
    strings        an ideal plucked string: mode shapes and pluck amplitudes
    chart_style    colours and axis styling shared by every chart
    cli            command-line options, interval keys, and saving or showing a figure
"""
