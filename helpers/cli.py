"""Command-line plumbing shared by the chart generators.

Every matplotlib chart takes -o/--output, -d/--outdir and --show, picks a
non-interactive backend when saving, and either opens a window or writes a PNG. Each
generator owns its default file name. A generator does:

    def main(argv=None):
        parser = argparse.ArgumentParser(...)
        add_output_args(parser, "my_chart.png")
        args = parser.parse_args(argv)
        plt = pyplot(args)
        ...
        finish(fig, args)
"""
import argparse
from pathlib import Path

from helpers.interval_data import INTERVAL_KEYS

# Keys that used to exist, and what they are called now.
RENAMED_KEYS = {"d5": "TT"}

# Charts are saved in plots/ at the repository root, unless -o or -d says otherwise.
OUT_DIR = Path(__file__).resolve().parent.parent / "plots"


def add_output_args(parser, filename):
    """Add -o/--output, -d/--outdir and --show to an ArgumentParser. Without -o the chart
    is saved as DIR/filename; a generator may change args.filename after parsing (for
    example to name the file after its interval)."""
    parser.set_defaults(filename=filename)
    kind = Path(filename).suffix.lstrip(".").upper() or "image"
    parser.add_argument("-o", "--output", metavar="FILE",
                        help=f"{kind} file to write (default: DIR/{filename})")
    parser.add_argument("-d", "--outdir", type=Path, default=OUT_DIR, metavar="DIR",
                        help=f"folder for the {kind} when -o isn't given, created if needed "
                             "(default: plots/ in the repository)")
    parser.add_argument("--show", action="store_true",
                        help="open an interactive window instead of saving a file")


def output_path(args):
    """Where to save: -o if given, otherwise DIR/filename."""
    return Path(args.output) if args.output else args.outdir.expanduser() / args.filename


def interval_key(text):
    """argparse type for an interval key, matched case-sensitively against INTERVALS,
    with a hint when only the case is wrong (m = minor, M = major, ...)."""
    if text in INTERVAL_KEYS:
        return text
    if text in RENAMED_KEYS:
        raise argparse.ArgumentTypeError(
            f"interval {text!r} is now {RENAMED_KEYS[text]!r} (45/32 is an augmented "
            "fourth, not a diminished fifth; the key is TT for tritone)")
    same_letters = [k for k in INTERVAL_KEYS if k.lower() == text.lower()]
    hint = (f" Did you mean {' or '.join(same_letters)}? Keys are case-sensitive: "
            "m = minor, M = major, P = perfect, TT = tritone." if same_letters else "")
    raise argparse.ArgumentTypeError(
        f"unknown interval {text!r}: choose one of {', '.join(INTERVAL_KEYS)}.{hint}")


def pyplot(args):
    """Import matplotlib.pyplot with a backend that suits args.show, and return it."""
    import matplotlib
    if not args.show:
        matplotlib.use("Agg")           # no window needed when only saving
    import matplotlib.pyplot as plt
    return plt


def finish(fig, args):
    """Show the figure in a window, or save it and say where. Returns the saved path
    (None when shown). The figure is closed afterwards, so generators can run one after
    another in the same process."""
    import matplotlib.pyplot as plt
    if args.show:
        plt.show()
        return None
    out = output_path(args)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out}")
    return out


def finish_animation(anim, fig, args, fps, dpi=100):
    """Like finish, for a matplotlib FuncAnimation: play it in a window, or save it as
    a looping GIF (with Pillow, which matplotlib already depends on)."""
    import matplotlib.pyplot as plt
    from matplotlib.animation import PillowWriter
    if args.show:
        plt.show()
        return None
    out = output_path(args)
    out.parent.mkdir(parents=True, exist_ok=True)
    anim.save(out, writer=PillowWriter(fps=fps), dpi=dpi,
              savefig_kwargs={"facecolor": "white"})
    plt.close(fig)
    print(f"saved {out}")
    return out
