"""Every chart generator runs and writes its file. These render real charts, so they take
a minute or so; set NOTE_GRAPHS_FAST=1 to skip them."""
import contextlib
import io
import os
import tempfile
import unittest
from pathlib import Path

from PIL import Image

SLOW = unittest.skipIf(os.environ.get("NOTE_GRAPHS_FAST"), "NOTE_GRAPHS_FAST is set")

# Generator, its arguments (kept quick: few GIF frames), and the file it should write.
CHARTS = [
    ("plot_circle", [], "interval_circle.png"),
    ("plot_beating", [], "beating.png"),
    ("plot_repeat", [], "waveform_repeat.png"),
    ("plot_harmonics", ["m2"], "harmonic_roughness_minor_second.png"),
    ("plot_harmonics", ["P5", "-n", "12"], "harmonic_roughness_fifth.png"),
    ("plot_harmonics", ["m2", "--level", "70"], "harmonic_roughness_minor_second_70db.png"),
    ("plot_beating", ["--level"], "beating_70db.png"),
    ("plot_string", ["--frames", "24"], "string_modes.gif"),
    ("plot_string", ["-p", "0.5", "-n", "12", "--frames", "24"], "string_modes.gif"),
    ("plot_power_chord", ["--frames", "48"], "power_chord_strings.gif"),
    ("plot_power_chord", ["--third", "--equal", "--frames", "48"], "major_chord_strings.gif"),
    ("plot_power_chord", ["--minor", "--frames", "48"], "minor_chord_strings.gif"),
    ("plot_power_chord", ["--chord", "diminished-7th", "--frames", "48"],
     "diminished_7th_chord_strings.gif"),
    ("plot_power_chord", ["--chord", "minor-add-b9", "--equal", "--frames", "48"],
     "minor_add_flat9_chord_strings.gif"),
    ("plot_power_chord", ["--third", "--fret", "1", "--frames", "48"], "major_chord_strings.gif"),
    ("plot_power_chord", ["--level", "85", "--frames", "48"], "power_chord_strings.gif"),
    ("plot_takagi", [], "takagi_curve.png"),
    ("plot_takagi", ["-w", "0.25"], "takagi_curve.png"),
]

# Interactive pages: generator, arguments, the file it should write, and text it should hold.
WEB_CHARTS = [
    ("plot_repeat_web", [], "waveform_repeat.html", "Dominant 7th"),
    ("plot_circle_web", [], "interval_circle.html", "Minor Seventh"),
    ("plot_takagi_web", ["-n", "4"], "takagi_curve.html", "Takagi"),
    ("plot_harmonics_web", ["m3"], "harmonic_roughness_minor_third.html", "Minor Third"),
    ("plot_harmonics_web", ["P5", "--level", "70"], "harmonic_roughness_fifth_70db.html",
     "loudness-weighted"),
    ("plot_beating_web", [], "beating.html", "locked pairs"),
    ("plot_beating_web", ["--level"], "beating_70db.html", "loudness-weighted"),
    ("plot_pickup_web", ["-n", "4"], "power_chord_pickup.html", "harmonics per string"),
    ("plot_pickup_web", ["--chord", "diminished", "-n", "3"], "diminished_chord_pickup.html",
     "a window of it"),
]


def run(module, argv):
    """Run generators.<module>.main(argv), keeping its 'saved ...' line quiet."""
    import importlib
    with contextlib.redirect_stdout(io.StringIO()):
        importlib.import_module(f"generators.{module}").main(argv)


@SLOW
class Charts(unittest.TestCase):
    def test_every_chart_renders(self):
        for module, argv, filename in CHARTS:
            with self.subTest(module=module, argv=argv), tempfile.TemporaryDirectory() as d:
                run(module, [*argv, "-d", d])
                out = Path(d) / filename
                self.assertTrue(out.is_file(), out)
                with Image.open(out) as im:
                    self.assertGreater(im.size[0], 500)
                    if out.suffix == ".gif":
                        self.assertGreater(im.n_frames, 1)

    def test_web_charts_write_pages(self):
        for module, argv, filename, expect in WEB_CHARTS:
            with self.subTest(module=module, argv=argv), tempfile.TemporaryDirectory() as d:
                run(module, [*argv, "-d", d])
                page = (Path(d) / filename).read_text(encoding="utf-8")
                self.assertIn("cdn.plot.ly", page)
                self.assertIn("Plotly.newPlot", page)
                self.assertIn(expect, page)

    def test_terminal_charts_print(self):
        import importlib
        for module in ("plot_intervals", "plot_numberline"):
            with self.subTest(module=module):
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    importlib.import_module(f"generators.{module}").main()
                self.assertTrue(buf.getvalue().strip())


class Options(unittest.TestCase):
    """Bad options fail with a message instead of drawing something wrong."""
    def test_rejects_out_of_range_options(self):
        bad = [
            ("plot_string", ["-n", "0"]), ("plot_string", ["-p", "1"]),
            ("plot_power_chord", ["--fret", "13"]), ("plot_power_chord", ["-o", "x.png"]),
            ("plot_power_chord", ["--level", "100"]), ("plot_power_chord", ["--third", "--minor"]),
            ("plot_power_chord", ["--minor", "--chord", "diminished"]),
            ("plot_harmonics", ["--level", "30"]), ("plot_beating", ["--level", "95"]),
            ("plot_takagi", ["-w", "1"]), ("plot_harmonics", ["m9"]),
            ("plot_repeat_web", ["-t", "0"]), ("plot_pickup_web", ["-n", "1"]), ("plot_takagi_web", ["-n", "1"]),
            ("plot_beating_web", ["--level", "95"]), ("plot_harmonics_web", ["m9"]),
        ]
        for module, argv in bad:
            with self.subTest(module=module, argv=argv), \
                    contextlib.redirect_stderr(io.StringIO()), \
                    self.assertRaises(SystemExit):
                run(module, argv)


if __name__ == "__main__":
    unittest.main()
