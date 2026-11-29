#!/usr/bin/env python3
"""Render one chart to a scratch folder and, for an animation, save a few of its frames
as PNGs, to look at a change without opening the GIF. Not a test; a helper for checking
charts by eye.

    python3 -m tests.preview_frames plot_power_chord --third --equal
    python3 -m tests.preview_frames plot_string -p 0.5 --frame 0 20
    python3 -m tests.preview_frames plot_takagi -w 0.25

Everything after the generator name goes to the generator, except --frame N [N ...]
(which frames to save; default: the first, and one a third of the way in). Output goes
to tests/_previews/ (ignored by git), or the folder in NOTE_GRAPHS_PREVIEWS.
"""
import contextlib
import importlib
import io
import os
import sys
from pathlib import Path

from PIL import Image

OUT = Path(os.environ.get("NOTE_GRAPHS_PREVIEWS",
                          Path(__file__).resolve().parent / "_previews"))
FAST_FRAMES = {"plot_string": "24", "plot_power_chord": "48"}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0].startswith("-"):
        sys.exit(__doc__)
    module, rest = argv[0].removeprefix("generators."), argv[1:]
    frames = []
    if "--frame" in rest:
        k = rest.index("--frame")
        j = k + 1
        while j < len(rest) and rest[j].isdigit():
            frames.append(int(rest[j]))
            j += 1
        rest = rest[:k] + rest[j:]
    if module in FAST_FRAMES and "--frames" not in rest:
        rest += ["--frames", FAST_FRAMES[module]]
    OUT.mkdir(parents=True, exist_ok=True)
    before = {p: p.stat().st_mtime for p in OUT.iterdir()}
    with contextlib.redirect_stdout(io.StringIO()) as buf:
        importlib.import_module(f"generators.{module}").main([*rest, "-d", str(OUT)])
    saved = Path(buf.getvalue().strip().removeprefix("saved "))
    print(f"chart: {saved}")
    if saved.suffix != ".gif":
        return
    with Image.open(saved) as im:
        for f in frames or [0, im.n_frames // 3]:
            im.seek(min(f, im.n_frames - 1))
            png = OUT / f"{saved.stem}_frame{f}.png"
            im.convert("RGB").save(png)
            print(f"frame: {png}")


if __name__ == "__main__":
    main()
