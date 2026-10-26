"""Memory decay of state variables whose timescales double level by level (section
4.4 of invariants.md).
"""

import numpy as np

EXPONENT = 0.5
TOLERANCE = 0.1
LEVELS = (2, 3, 10, 20, 100)


def influence(m, t):
    tau = 2.0 ** np.arange(m)
    return (tau**-EXPONENT * np.exp(-t[:, None] / tau)).sum(axis=1)


def local_exponent(m, t, ratio=1.01):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log(influence(m, t * ratio) / influence(m, t)) / np.log(ratio)


def power_law_range(m):
    """Start and end of the longest range where the decay is close to t**-0.5."""
    t = np.logspace(-2, 40, 8401)
    close = np.abs(local_exponent(m, t) + EXPONENT) < TOLERANCE
    best, start = (0, 0), None
    for i, inside in enumerate(np.append(close, False)):
        if inside and start is None:
            start = i
        elif not inside and start is not None:
            if i - start > best[1] - best[0]:
                best = (start, i)
            start = None
    return t[best[0]], t[best[1] - 1]


def main():
    print(f"Local exponent within {TOLERANCE} of -{EXPONENT}")
    print("levels  slowest timescale     from        to   decades")
    for m in LEVELS:
        start, end = power_law_range(m)
        decades = np.log10(end / start)
        print(f"{m:>6}  {2.0 ** (m - 1):>17.3g}  {start:>8.3g}  {end:>8.3g}  {decades:>8.1f}")


if __name__ == "__main__":
    main()
