"""SGD steps to learn majority and parity of 3 of N bits read through a linear RNN
with a diagonal complex recurrence, whose input weight of the bit k steps back is
lambda**k u elementwise (section 11.8 of invariants.md). Takes about 10 minutes on
8 cores.
"""

import math
import os
from multiprocessing import Pool

# one BLAS thread per worker process; the matrices are small
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np  # noqa: E402

from memory_shared import (  # noqa: E402
    BATCH,
    DRIFT_STEPS,
    LEVEL,
    MAX_STEPS,
    N,
    NOISES,
    RATE,
    SEEDS,
    TARGETS,
    TEST,
    WHERE,
    WIDTH,
    target,
)

# N real components as N / 2 complex ones
COMPLEX = N // 2
# power of lambda for the bit at each time
POWERS = np.arange(N)[::-1]
MEMORY_RATES = (0.01, 0.001)
SMALLEST_DECAY = 0.9


def largest_share(positions):
    """Largest share of the squared input weights on these time points that any
    normal A can give: the shares are ratios of positive mixtures of r**(2k)."""
    shares = []
    for r in np.exp(np.linspace(-3.0, 3.0, 6001)):
        norms = r ** (2.0 * POWERS)
        shares.append(norms[list(positions)].sum() / norms.sum())
    return max(shares)


def accuracy_bound(share, noise):
    """Upper bounds on the accuracy of any readout of majority and of parity of 3 bits
    whose squared input weights add up to share * N, under Gaussian noise of standard
    deviation noise. Even given the other bits, two inputs that differ only in bit k
    give states 2 |w_k| apart, and no readout tells them apart with error below
    Q(|w_k| / noise); pairing the inputs of the two labels this way bounds the error."""
    # the bound on the error is smallest when the 3 squared weights are equal
    q = 0.5 * math.erfc(math.sqrt(share * N / 3) / noise / math.sqrt(2))
    # majority: 3 of the 4 pairs, each of probability 1/4, differ in one bit; parity: all 4
    return 1 - 0.75 * q, 1 - q


def input_weights(log_size, angle, u):
    """d x N real input weights, and the COMPLEX x N complex ones they come from."""
    powers = np.exp((log_size + 1j * angle)[:, None] * POWERS)
    weights = u[:, None] * powers
    return np.vstack([weights.real, weights.imag]), weights, powers


def run(memory_rate, name, where, noise, seed, steps=MAX_STEPS):
    """Steps until validation accuracy first reaches LEVEL (None if never), the best
    accuracy, and the share of the squared input weights on the 3 bits at the end.
    Labels are random if name is None."""
    positions = WHERE[where]
    rng = np.random.default_rng(seed)
    log_size = np.log(rng.uniform(SMALLEST_DECAY, 1.0, COMPLEX))
    angle = rng.uniform(0.0, 2 * np.pi, COMPLEX)
    u = rng.standard_normal(COMPLEX) + 1j * rng.standard_normal(COMPLEX)
    w, _, _ = input_weights(log_size, angle, u)
    # squared Frobenius norm N, as in section 11.6
    u *= math.sqrt(N) / np.linalg.norm(w)
    w, weights, powers = input_weights(log_size, angle, u)
    w1 = rng.standard_normal((N, WIDTH)) / np.sqrt(N)
    b1 = rng.standard_normal(WIDTH)
    w2 = rng.standard_normal(WIDTH) / np.sqrt(WIDTH)
    b2 = 0.0
    test_bits = rng.choice((-1.0, 1.0), (TEST, N))
    test_noise = noise * rng.standard_normal((TEST, N))
    best = 0.0
    reached = None
    next_check = 1
    for step in range(1, steps + 1):
        bits = rng.choice((-1.0, 1.0), (BATCH, N))
        targets = rng.choice((-1.0, 1.0), BATCH) if name is None else target(name, positions, bits)
        h = bits @ w.T + noise * rng.standard_normal((BATCH, N))
        hidden = np.maximum(h @ w1 + b1, 0.0)
        margin = targets * (hidden @ w2 + b2)
        # gradient of log(1 + exp(-margin)) with respect to the output
        grad_out = -targets / (1.0 + np.exp(margin)) / BATCH
        grad_hidden = np.outer(grad_out, w2) * (hidden > 0)
        grad_w = (grad_hidden @ w1.T).T @ bits
        w2 -= RATE * hidden.T @ grad_out
        b2 -= RATE * grad_out.sum()
        w1 -= RATE * h.T @ grad_hidden
        b1 -= RATE * grad_hidden.sum(axis=0)
        # the real and imaginary parts of the gradient as one complex number
        grad = grad_w[:COMPLEX] + 1j * grad_w[COMPLEX:]
        through_power = (POWERS * np.conj(grad) * weights).sum(axis=1)
        log_size -= memory_rate * through_power.real
        angle += memory_rate * through_power.imag
        u -= memory_rate * (grad * np.conj(powers)).sum(axis=1)
        w, weights, powers = input_weights(log_size, angle, u)
        scale = math.sqrt(N) / np.linalg.norm(w)
        u *= scale
        w, weights = w * scale, weights * scale
        if name is not None and step == next_check:
            # check about every 2% of the steps so far
            next_check = max(step + 1, math.ceil(step * 1.02))
            out = np.maximum((test_bits @ w.T + test_noise) @ w1 + b1, 0.0) @ w2 + b2
            best = max(best, np.mean(np.sign(out) == target(name, positions, test_bits)))
            if best >= LEVEL:
                reached = step
                break
    share = float((w[:, positions] ** 2).sum() / N)
    return reached, best, share


def main():
    jobs = [
        (memory_rate, name, where, noise, seed)
        for memory_rate in MEMORY_RATES
        for name in TARGETS
        for where in WHERE
        for noise in NOISES
        for seed in range(SEEDS)
    ]
    drift_jobs = [(memory_rate, None, "newest", 0.0, seed, DRIFT_STEPS) for memory_rate in MEMORY_RATES for seed in range(SEEDS)]
    # the noisy runs, which may never reach the level, first
    jobs.sort(key=lambda j: -j[3])
    with Pool() as pool:
        results = dict(zip(jobs, pool.starmap(run, jobs, chunksize=1)))
        drift = dict(zip(drift_jobs, pool.starmap(run, drift_jobs, chunksize=1)))

    noise = max(NOISES)
    print("Largest share of the squared input weights on the 3 bits with a normal A (0.15 if equal),")
    print(f"and the upper bounds it gives on the accuracy of any readout of majority / parity, noise {noise}")
    for where, positions in WHERE.items():
        share = largest_share(positions)
        print(f"  {where:>6}: {share:.3f}, " + " / ".join(f"{b:.3f}" for b in accuracy_bound(share, noise)))

    print(f"\nN = d = {N}. Median steps until validation accuracy {LEVEL} ({SEEDS} seeds), and the median share")
    print(f"on the 3 bits at the end; NR:a: at least one run did not reach it in {MAX_STEPS} steps, a the best accuracy across runs")
    print("   target  noise  rate " + "".join(f"{where:>16}" for where in WHERE))
    for name in TARGETS:
        for noise in NOISES:
            for memory_rate in MEMORY_RATES:
                cells = ""
                for where in WHERE:
                    runs = [results[memory_rate, name, where, noise, seed] for seed in range(SEEDS)]
                    steps = [r[0] for r in runs]
                    cell = f"NR:{max(r[1] for r in runs):.2f}" if None in steps else f"{np.median(steps):.0f}"
                    cells += f"{cell + f' ({np.median([r[2] for r in runs]):.2f})':>16}"
                print(f"{name:>9}  {noise:>5}  {memory_rate:<5}{cells}")

    print(f"\nRandom labels, no noise: share on the newest 3 bits after {DRIFT_STEPS} steps (median; 0.15 if equal)")
    for memory_rate in MEMORY_RATES:
        shares = [drift[memory_rate, None, "newest", 0.0, seed, DRIFT_STEPS][2] for seed in range(SEEDS)]
        print(f"  rate {memory_rate}: {np.median(shares):.2f}")


if __name__ == "__main__":
    main()
