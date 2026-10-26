"""How the coupling between bits sets how fast one bit is scrambled (section 6.4 of
invariants.md). Takes about 20 seconds.
"""

import numpy as np

SEEDS = 20


def oriented(first, second, rng):
    swap = rng.random(first.size) < 0.5
    return np.where(swap, second, first), np.where(swap, first, second)


def neighbor_pairs(n, step, rng):
    first = np.arange(step % 2, n, 2)
    return oriented(first, (first + 1) % n, rng)


def random_pairs(n, rng):
    order = rng.permutation(n)
    return oriented(order[0::2], order[1::2], rng)


def decoding_sizes(n, steps, pairs):
    """Number of current bits whose parity is X, after each step."""
    readout = np.zeros(n, dtype=bool)
    readout[0] = True
    sizes = []
    for step in range(steps):
        i, j = pairs(step)
        ri, rj = readout[i].copy(), readout[j].copy()
        readout[i] = rj
        readout[j] = ri ^ rj
        sizes.append(int(readout.sum()))
    return np.array(sizes)


def first_step_reaching(sizes, target):
    reached = np.nonzero(sizes >= target)[0]
    return int(reached[0]) + 1 if reached.size else None


def runs(n, steps, connection):
    """Decoding-set sizes for SEEDS random runs, one row per run."""
    rows = []
    for seed in range(SEEDS):
        rng = np.random.default_rng(seed)
        if connection == "neighbors":
            rows.append(decoding_sizes(n, steps, lambda s: neighbor_pairs(n, s, rng)))
        else:
            rows.append(decoding_sizes(n, steps, lambda _: random_pairs(n, rng)))
    return np.array(rows)


def median_first_step(rows, target):
    steps = [first_step_reaching(row, target) for row in rows]
    return None if None in steps else float(np.median(steps))


def main():
    n, steps = 128, 256
    shown = (1, 2, 4, 8, 16, 32, 64, 128, 256)
    print(f"Bits to gather to recover X, N = {n}, mean of {SEEDS} runs")
    print("step       " + "".join(f"{s:>7}" for s in shown))
    for connection in ("neighbors", "random"):
        mean = runs(n, steps, connection).mean(axis=0)
        print(f"{connection:<11}" + "".join(f"{mean[s - 1]:>7.1f}" for s in shown))

    print("\nSteps until a quarter of all bits must be gathered (median)")
    print("     N  neighbors  random")
    for n in (32, 128, 512, 2048):
        near = median_first_step(runs(n, 4 * n, "neighbors"), n / 4)
        pairs = median_first_step(runs(n, 4 * n, "random"), n / 4)
        print(f"{n:>6}  {near:>9.0f}  {pairs:>6.0f}")


if __name__ == "__main__":
    main()
