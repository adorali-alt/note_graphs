#!/usr/bin/env python3
"""Terminal bar plot of Just Scale vs Equal Temperament ratios. Standard library only.

Usage (from the repository root): python3 -m generators.plot_intervals
"""
import math

from helpers.interval_data import INTERVALS

data = [(iv.name, float(iv.just), iv.equal) for iv in INTERVALS]

WIDTH = 50           # bar width in characters at ratio 2.0
LO, HI = 1.0, 2.0    # axis range
label_w = max(len(name) for name, _, _ in data)


def bar(value, char):
    n = round((value - LO) / (HI - LO) * WIDTH)
    return char * max(n, 0)


def main():
    print("Ratio to fundamental: Just Scale (█) vs Equal Temperament (░)\n")
    mid = (LO + HI) / 2
    print(f"{'':{label_w}}  {LO:.2f}{mid:^{WIDTH - 4}.2f}{HI:.2f}")
    for name, just, equal in data:
        cents = 1200 * math.log2(just / equal)
        print(f"{name:{label_w}}  {bar(just, '█')} {just + 1e-9:.4f}")
        print(f"{'':{label_w}}  {bar(equal, '░')} {equal:.5f}  ({cents:+.1f} cents)")
        print()


if __name__ == "__main__":
    main()
