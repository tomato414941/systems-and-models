"""SGD steps to learn majority and parity of 3 of N bits read through a noisy
memory whose input weights have a fixed total norm (section 11.6 of
invariants.md). Takes about 5 minutes on 8 cores.
"""

import math
import os
from multiprocessing import Pool

# one BLAS thread per worker process; the matrices are small
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np  # noqa: E402

N = 20
WIDTH = 128
BATCH = 32
RATE = 0.1
TEST = 4000
SEEDS = 5
MAX_STEPS = 200_000
LEVELS = (0.7, 0.9)
POSITIONS = (0, 1, 2)
TARGETS = ("majority", "parity")
KINDS = ("equal", "learned", "oracle")
NOISES = (0.0, 0.5, 0.7, 1.0)
BAYES_SAMPLES = 400_000


def target(name, bits):
    r = bits[:, POSITIONS]
    return np.sign(r.sum(axis=1)) if name == "majority" else r.prod(axis=1)


def with_total_strength(w):
    """Scale w so that its squared Frobenius norm is N."""
    return w * np.sqrt(N) / np.linalg.norm(w)


def initial_memory(kind, rng):
    if kind == "oracle":
        w = np.zeros((N, N))
        w[range(3), POSITIONS] = 1.0
        return with_total_strength(w)
    q, _ = np.linalg.qr(rng.standard_normal((N, N)))
    return q


def capacity(noise):
    """Capacity in bits of the memory with equal weights (N Gaussian channels)."""
    return math.inf if noise == 0 else N / 2 * math.log2(1 + 1 / noise**2)


def bayes_accuracy(name, strength, noise, rng):
    """Bayes-optimal accuracy when each of the 3 bits has input weight of this norm."""
    if noise == 0:
        return 1.0
    bits = rng.choice((-1.0, 1.0), (BAYES_SAMPLES, 3))
    seen = strength * bits + noise * rng.standard_normal(bits.shape)
    # probability that each bit is +1, given what is seen
    p = 1.0 / (1.0 + np.exp(-2.0 * strength * seen / noise**2))
    if name == "parity":
        guess = np.sign(np.prod(2 * p - 1, axis=1))
    else:
        plus = p[:, 0] * p[:, 1] + p[:, 0] * p[:, 2] + p[:, 1] * p[:, 2] - 2 * p.prod(axis=1)
        guess = np.where(plus >= 0.5, 1.0, -1.0)
    truth = np.sign(bits.sum(axis=1)) if name == "majority" else bits.prod(axis=1)
    return float(np.mean(guess == truth))


def run(kind, name, noise, seed):
    """Steps until validation accuracy first reaches each level, the best accuracy, and
    the share of the squared input weights on the 3 bits at the end."""
    rng = np.random.default_rng(seed)
    w = initial_memory(kind, rng)
    w1 = rng.standard_normal((N, WIDTH)) / np.sqrt(N)
    b1 = rng.standard_normal(WIDTH)
    w2 = rng.standard_normal(WIDTH) / np.sqrt(WIDTH)
    b2 = 0.0
    test_bits = rng.choice((-1.0, 1.0), (TEST, N))
    test_noise = noise * rng.standard_normal((TEST, N))
    test_out = target(name, test_bits)
    reached = {}
    best = 0.0
    next_check = 1
    for step in range(1, MAX_STEPS + 1):
        bits = rng.choice((-1.0, 1.0), (BATCH, N))
        targets = target(name, bits)
        h = bits @ w.T + noise * rng.standard_normal((BATCH, N))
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
            w = with_total_strength(w - RATE * grad_h.T @ bits)
        if step == next_check:
            # check about every 2% of the steps so far
            next_check = max(step + 1, math.ceil(step * 1.02))
            out = np.maximum((test_bits @ w.T + test_noise) @ w1 + b1, 0.0) @ w2 + b2
            accuracy = np.mean(np.sign(out) == test_out)
            best = max(best, accuracy)
            for level in LEVELS:
                if level not in reached and accuracy >= level:
                    reached[level] = step
            if len(reached) == len(LEVELS):
                break
    share = float((w[:, POSITIONS] ** 2).sum() / N)
    return [reached.get(level) for level in LEVELS], best, share


def cell(runs, i):
    steps = [r[0][i] for r in runs]
    if None in steps:
        return f"NR:{max(r[1] for r in runs):.2f}"
    return f"{np.median(steps):.0f}"


def main():
    jobs = [
        (kind, name, noise, seed)
        for kind in KINDS
        for name in TARGETS
        for noise in NOISES
        for seed in range(SEEDS)
    ]
    jobs.sort(key=lambda j: -j[2])
    with Pool() as pool:
        results = dict(zip(jobs, pool.starmap(run, jobs, chunksize=1)))

    rng = np.random.default_rng(0)
    print(f"N = {N}. Capacity with equal weights, in bits:")
    print("  " + "   ".join(f"noise {s}: {capacity(s):.1f}" for s in NOISES))
    print("\nBayes-optimal accuracy, with the input weight norm of each of the 3 bits")
    print("  equal (1) and all on the 3 bits (sqrt(N / 3))")
    for name in TARGETS:
        cells = "   ".join(
            f"noise {s}: {bayes_accuracy(name, 1.0, s, rng):.3f} / "
            f"{bayes_accuracy(name, math.sqrt(N / 3), s, rng):.3f}"
            for s in NOISES
        )
        print(f"{name:>9}  {cells}")

    print(f"\nMedian steps until validation accuracy {LEVELS[0]} / {LEVELS[1]} ({SEEDS} seeds);")
    print("NR:a: at least one run did not reach the level; a is the best accuracy across runs")
    print("   target   memory" + "".join(f"{f'noise {s}':>18}" for s in NOISES))
    for name in TARGETS:
        for kind in KINDS:
            cells = ""
            for s in NOISES:
                runs = [results[kind, name, s, seed] for seed in range(SEEDS)]
                cells += f"{cell(runs, 0) + ' / ' + cell(runs, 1):>18}"
            print(f"{name:>9}  {kind:>7}{cells}")

    print("\nLearned memory: share of the squared input weights on the 3 bits at the end (median)")
    for name in TARGETS:
        shares = [
            np.median([results["learned", name, s, seed][2] for seed in range(SEEDS)]) for s in NOISES
        ]
        print(f"{name:>9}  " + "   ".join(f"noise {s}: {v:.2f}" for s, v in zip(NOISES, shares)))


if __name__ == "__main__":
    main()
