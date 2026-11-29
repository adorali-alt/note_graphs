#!/usr/bin/env python3
"""Tiny dependency manager for the chart generators (standard library only).

Reads requirements.txt, reports which libraries are missing, and installs
just those with pip into the Python that runs this script.

Usage:
    python3 install_deps.py             # install anything missing
    python3 install_deps.py --check     # only report; exit code 1 if something is missing
    python3 install_deps.py -r other.txt
"""
import argparse
import importlib.util
import re
import subprocess
import sys
from pathlib import Path

# Package name -> import name, for the few cases where they differ.
IMPORT_NAMES = {"pillow": "PIL", "scikit-learn": "sklearn", "pyyaml": "yaml"}


def parse_requirements(path):
    """Return [(full requirement line, bare package name), ...]."""
    reqs = []
    for raw in path.read_text().splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        name = re.split(r"[<>=!~;\[ ]", line, maxsplit=1)[0]
        reqs.append((line, name))
    return reqs


def is_installed(name):
    module = IMPORT_NAMES.get(name.lower(), name.replace("-", "_"))
    return importlib.util.find_spec(module) is not None


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-r", "--requirements", type=Path, default=here / "requirements.txt")
    parser.add_argument("--check", action="store_true", help="report only, don't install")
    args = parser.parse_args()

    if not args.requirements.is_file():
        sys.exit(f"requirements file not found: {args.requirements}")

    reqs = parse_requirements(args.requirements)
    for line, name in reqs:
        print(f"  {'ok     ' if is_installed(name) else 'MISSING'}  {line}")

    missing = [line for line, name in reqs if not is_installed(name)]
    if not missing:
        print("All dependencies are installed.")
        return 0
    if args.check:
        print(f"{len(missing)} missing. Run without --check to install.")
        return 1

    print(f"\nInstalling: {' '.join(missing)}")
    result = subprocess.run([sys.executable, "-m", "pip", "install", *missing])
    if result.returncode != 0:
        print(
            "\npip failed. If the error mentions an 'externally-managed environment', "
            "use a virtual environment:\n"
            "  python3 -m venv .venv && . .venv/bin/activate && python3 install_deps.py",
            file=sys.stderr,
        )
        return result.returncode

    still_missing = [line for line, name in reqs if not is_installed(name)]
    if still_missing:
        print(f"Still missing after install: {' '.join(still_missing)}", file=sys.stderr)
        return 1
    print("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())