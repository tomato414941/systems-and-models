"""SGD steps to learn majority and parity of 3 of N bits read through a memory of
d dimensions (section 11.5 of invariants.md). Takes about 5 minutes on 8 cores.
"""

import math
import os
from multiprocessing import Pool

# one BLAS thread per worker process; the matrices are small
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np  # noqa: E402

WIDTH = 128
BATCH = 32
RATE = 0.1
TEST = 2000
SEEDS = 5
MAX_STEPS = 200_000
LEVELS = (0.7, 0.95)
POSITIONS = (0, 1, 2)
TARGETS = ("majority", "parity")
KINDS = ("random", "learned", "oracle")

SIZES = (10, 20, 40)
SMALL = 5
WIDE_N = 40
DIMS = (3, 5, 10, 20, 40)


def target(name, bits):
    r = bits[:, POSITIONS]
    return np.sign(r.sum(axis=1)) if name == "majority" else r.prod(axis=1)


def unit_columns(w):
    return w / np.linalg.norm(w, axis=0)


def initial_memory(kind, d, n, rng):
    """d x n matrix whose unit columns are the directions the n bits are written in."""
    if kind != "oracle":
        return unit_columns(rng.standard_normal((d, n)))
    # the 3 bits of the target in their own directions, the rest in the others
    w = np.zeros((d, n))
    w[range(3), POSITIONS] = 1.0
    rest = [i for i in range(n) if i not in POSITIONS]
    if d > 3:
        w[3:, rest] = unit_columns(rng.standard_normal((d - 3, len(rest))))
    return w


def run(kind, name, d, n, seed):
    """Steps until test accuracy first reaches each level, and the best accuracy."""
    rng = np.random.default_rng(seed)
    w = initial_memory(kind, d, n, rng)
    w1 = rng.standard_normal((d, WIDTH)) / np.sqrt(n)
    b1 = rng.standard_normal(WIDTH)
    w2 = rng.standard_normal(WIDTH) / np.sqrt(WIDTH)
    b2 = 0.0
    test_bits = rng.choice((-1.0, 1.0), (TEST, n))
    test_out = target(name, test_bits)
    reached = {}
    best = 0.0
    next_check = 1
    for step in range(1, MAX_STEPS + 1):
        bits = rng.choice((-1.0, 1.0), (BATCH, n))
        targets = target(name, bits)
        h = bits @ w.T
        hidden = np.maximum(h @ w1 + b1, 0.0)
        margin = targets * (hidden @ w2 + b2)
        # gradient of log(1 + exp(-margin)) with respect to the output
        grad_out = -targets / (1.0 + np.exp(margin)) / BATCH
        grad_hidden = np.outer(grad_out, w2) * (hidden > 0)
        grad_h = grad_hidden @ w1.T
        w2 -= RATE * hidden.T @ grad_out
        b2 -= RATE * grad_out.sum()
        w1 -= RATE * h.T @ grad_hidden
        b1 -= RATE * grad_hidden.sum(axis=0)
        if kind == "learned":
        # every bit stays written at the same strength; only how it is spread is learned
            w = unit_columns(w - RATE * grad_h.T @ bits)
        if step == next_check:
            # check about every 2% of the steps so far
            next_check = max(step + 1, math.ceil(step * 1.02))
            out = np.maximum(test_bits @ w.T @ w1 + b1, 0.0) @ w2 + b2
            accuracy = np.mean(np.sign(out) == test_out)
            best = max(best, accuracy)
            for level in LEVELS:
                if level not in reached and accuracy >= level:
                    reached[level] = step
            if len(reached) == len(LEVELS):
                break
    return [reached.get(level) for level in LEVELS], best


def cell(runs, i):
    steps = [r[0][i] for r in runs]
    if None in steps:
        return f"<{max(r[1] for r in runs):.2f}"
    return f"{np.median(steps):.0f}"


def main():
    size_jobs = [
        (kind, name, d, n, seed)
        for n in SIZES
        for kind, d in (("learned", n), ("random", SMALL), ("learned", SMALL), ("oracle", SMALL))
        for name in TARGETS
        for seed in range(SEEDS)
    ]
    dim_jobs = [
        (kind, name, d, WIDE_N, seed)
        for d in DIMS
        for kind in KINDS
        for name in TARGETS
        for seed in range(SEEDS)
    ]
    jobs = list(dict.fromkeys(size_jobs + dim_jobs))
    # the runs that may never reach the levels first, so that no worker is left with them at the end
    jobs.sort(key=lambda j: (j[0] != "random", -j[3]))
    with Pool() as pool:
        results = dict(zip(jobs, pool.starmap(run, jobs, chunksize=1)))

    def runs(kind, name, d, n):
        return [results[kind, name, d, n, seed] for seed in range(SEEDS)]

    print(f"Median steps until test accuracy {LEVELS[0]} / {LEVELS[1]} ({SEEDS} seeds);")
    print("<a: some run never reached the level, and a is the best accuracy of any run")
    print(f"\nMemory of d = {SMALL} dimensions, against d = N")
    print("   target  memory      d" + "".join(f"{f'N = {n}':>18}" for n in SIZES))
    for name in TARGETS:
        for kind, d in (("learned", None), ("random", SMALL), ("learned", SMALL), ("oracle", SMALL)):
            cells = "".join(
                f"{cell(runs(kind, name, d or n, n), 0) + ' / ' + cell(runs(kind, name, d or n, n), 1):>18}"
                for n in SIZES
            )
            print(f"{name:>9}  {kind:>7}  {d or 'N':>4}{cells}")

    print(f"\nN = {WIDE_N}, by the dimension d of the memory")
    print("   target  memory" + "".join(f"{f'd = {d}':>18}" for d in DIMS))
    for name in TARGETS:
        for kind in KINDS:
            cells = "".join(
                f"{cell(runs(kind, name, d, WIDE_N), 0) + ' / ' + cell(runs(kind, name, d, WIDE_N), 1):>18}"
                for d in DIMS
            )
            print(f"{name:>9}  {kind:>7}{cells}")


if __name__ == "__main__":
    main()
