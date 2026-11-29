#!/usr/bin/env python3
"""All intervals on one number line: Just Scale above the axis, Equal Temperament below.
Standard library only.

Usage (from the repository root): python3 -m generators.plot_numberline
"""
from helpers.interval_data import INTERVALS

data = [(iv.name, float(iv.just), iv.equal) for iv in INTERVALS]
KEYS = [iv.key for iv in INTERVALS]          # P=perfect, m=minor, M=major, TT=tritone

LO, HI = 1.0, 2.0
WIDTH = 100                      # columns between LO and HI
PAD = 2                          # left margin so labels at 1.0 aren't clipped


def col(v):
    return PAD + round((v - LO) / (HI - LO) * WIDTH)


def row(text_by_col):
    line = [" "] * (PAD + WIDTH + 4)
    for c, text in text_by_col.items():
        start = c - len(text) // 2       # centre each label on its column
        line[start:start + len(text)] = text
    return "".join(line).rstrip()


def main():
    just_labels, just_marks, eq_marks, eq_labels = {}, {}, {}, {}
    for key, (name, just, equal) in zip(KEYS, data):
        just_labels[col(just)] = key
        just_marks[col(just)] = "▼"
        eq_marks[col(equal)] = "▲"
        eq_labels[col(equal)] = key

    axis = {c: "━" for c in range(PAD, PAD + WIDTH + 1)}
    ticks = {}
    for i in range(11):
        c = PAD + i * WIDTH // 10
        axis[c] = "┿"
        ticks[c] = f"{LO + i * (HI - LO) / 10:.1f}"
    tick_line = [" "] * (PAD + WIDTH + 6)
    for c, text in ticks.items():
        start = c - len(text) // 2
        tick_line[start:start + len(text)] = text

    print("Just Scale (above, ▼)  vs  Equal Temperament (below, ▲)\n")
    print(row(just_labels))
    print(row(just_marks))
    print(row(axis))
    print(row(eq_marks))
    print(row(eq_labels))
    print("".join(tick_line).rstrip())
    print()

    print(f"{'':4}{'Interval':<18}{'Just':>9}{'Equal':>10}")
    for key, (name, just, equal) in zip(KEYS, data):
        print(f"{key:4}{name:<18}{just + 1e-9:>9.4f}{equal:>10.5f}")


if __name__ == "__main__":
    main()
