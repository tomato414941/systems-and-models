"""SGD steps to learn majority and parity of 3 of N bits read through a linear RNN
whose recurrent weights A and input weights u are shared by all time steps, so
that the input weight of the bit k steps back is A**k u (section 11.7 of
invariants.md). Takes about 20 minutes on 8 cores.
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
MAX_STEPS = 100_000
LEVEL = 0.9
TARGETS = ("majority", "parity")
WHERE = {"oldest": (0, 1, 2), "middle": (8, 9, 10), "newest": (17, 18, 19)}
NOISES = (0.0, 1.0)
# input weights learned freely, or A and u fixed or learned at one of these rates
KINDS = (("free", RATE), ("shared", 0.0), ("shared", 0.1), ("shared", 0.01), ("shared", 0.001))
DRIFT_STEPS = 1000
FIRST_STEP_SEEDS = 20
FIRST_STEP_SAMPLES = 100_000
FIRST_STEP_SIZE = 1e-3


def target(name, positions, bits):
    r = bits[:, positions]
    return np.sign(r.sum(axis=1)) if name == "majority" else r.prod(axis=1)


def input_weights(a, u):
    """d x N matrix whose column t is the input weight of the bit at time t."""
    columns = [u]
    for _ in range(N - 1):
        columns.append(a @ columns[-1])
    return np.stack(columns[::-1], axis=1)


def shared_gradient(a, w, grad_w):
    """Gradients with respect to A and u, given those with respect to the input weights."""
    d = len(a)
    back = np.zeros(d)
    grad_a = np.zeros((d, d))
    # column N - 1 - k of w and grad_w belongs to A**k u
    for k in range(N - 2, -1, -1):
        back = grad_w[:, N - 2 - k] + a.T @ back
        grad_a += np.outer(back, w[:, N - 1 - k])
    return grad_a, grad_w[:, N - 1] + a.T @ back


def initial(rng):
    """A, u, the input weights, and the readout weights at initialization."""
    a, _ = np.linalg.qr(rng.standard_normal((N, N)))
    u = rng.standard_normal(N)
    # squared Frobenius norm N, as in section 11.6
    u *= math.sqrt(N) / np.linalg.norm(input_weights(a, u))
    w1 = rng.standard_normal((N, WIDTH)) / np.sqrt(N)
    b1 = rng.standard_normal(WIDTH)
    w2 = rng.standard_normal(WIDTH) / np.sqrt(WIDTH)
    return a, u, input_weights(a, u), w1, b1, w2


def newest_share(w):
    return (w[:, list(WHERE["newest"])] ** 2).sum() / (w**2).sum()


def first_step(seed):
    """For random labels at initialization: the inner product of W with the descent
    direction; the rates at which a small step along it changes the share on the
    newest 3 bits, taken on W itself or on A and u; and for the latter, the relative
    rates of change of the squared input weights of the oldest and the newest bit."""
    rng = np.random.default_rng(seed)
    a, u, w, w1, b1, w2 = initial(rng)
    bits = rng.choice((-1.0, 1.0), (FIRST_STEP_SAMPLES, N))
    hidden = np.maximum(bits @ w.T @ w1 + b1, 0.0)
    # gradient with respect to the output, averaged over a random label
    grad_out = 0.5 * np.tanh(hidden @ w2 / 2) / FIRST_STEP_SAMPLES
    grad_hidden = np.outer(grad_out, w2) * (hidden > 0)
    grad_w = (grad_hidden @ w1.T).T @ bits
    grad_a, grad_u = shared_gradient(a, w, grad_w)
    free = w - FIRST_STEP_SIZE * grad_w
    shared = input_weights(a - FIRST_STEP_SIZE * grad_a, u - FIRST_STEP_SIZE * grad_u)
    sizes = (shared**2).sum(axis=0) / (w**2).sum(axis=0)
    # rates per unit step
    return (
        -(grad_w * w).sum(),
        (newest_share(free) - newest_share(w)) / FIRST_STEP_SIZE,
        (newest_share(shared) - newest_share(w)) / FIRST_STEP_SIZE,
        (sizes[0] - 1) / FIRST_STEP_SIZE,
        (sizes[-1] - 1) / FIRST_STEP_SIZE,
    )


def run(kind, memory_rate, name, where, noise, seed, steps=MAX_STEPS):
    """Steps until validation accuracy first reaches LEVEL (None if never), the best
    accuracy, and the share of the squared input weights on the 3 bits at the end.
    Labels are random if name is None."""
    positions = WHERE[where]
    rng = np.random.default_rng(seed)
    a, u, w, w1, b1, w2 = initial(rng)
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
        if kind == "free":
            w = w - memory_rate * grad_w
            w *= math.sqrt(N) / np.linalg.norm(w)
        elif memory_rate > 0:
            grad_a, grad_u = shared_gradient(a, w, grad_w)
            a = a - memory_rate * grad_a
            u = u - memory_rate * grad_u
            w = input_weights(a, u)
            # scaling u scales every input weight, keeping their shares
            scale = math.sqrt(N) / np.linalg.norm(w)
            u *= scale
            w *= scale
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


def label(kind, memory_rate):
    if kind == "free":
        return "free"
    return "fixed" if memory_rate == 0 else f"A, u at rate {memory_rate}"


def main():
    jobs = [
        (kind, memory_rate, name, where, noise, seed)
        for kind, memory_rate in KINDS
        for name in TARGETS
        for where in WHERE
        for noise in NOISES
        for seed in range(SEEDS)
    ]
    drift_jobs = [
        (kind, memory_rate, None, "newest", 0.0, seed, DRIFT_STEPS)
        for kind, memory_rate in KINDS
        if memory_rate > 0
        for seed in range(SEEDS)
    ]
    # the fixed memory and the noisy runs, which may never reach the level, first
    jobs.sort(key=lambda j: (j[1] != 0.0, -j[4]))
    with Pool() as pool:
        results = dict(zip(jobs, pool.starmap(run, jobs, chunksize=1)))
        drift = dict(zip(drift_jobs, pool.starmap(run, drift_jobs, chunksize=1)))
        first = np.array(pool.map(first_step, range(FIRST_STEP_SEEDS)))

    print(f"N = d = {N}. Median steps until validation accuracy {LEVEL} ({SEEDS} seeds);")
    print(f"NR:a: at least one run did not reach it in {MAX_STEPS} steps; a is the best accuracy across runs")
    print("   target  noise  memory              " + "".join(f"{where:>10}" for where in WHERE))
    for name in TARGETS:
        for noise in NOISES:
            for kind, memory_rate in KINDS:
                cells = ""
                for where in WHERE:
                    runs = [results[kind, memory_rate, name, where, noise, seed] for seed in range(SEEDS)]
                    steps = [r[0] for r in runs]
                    cell = f"NR:{max(r[1] for r in runs):.2f}" if None in steps else f"{np.median(steps):.0f}"
                    cells += f"{cell:>10}"
                print(f"{name:>9}  {noise:>5}  {label(kind, memory_rate):<20}{cells}")

    print("\nShare of the squared input weights on the 3 bits at the end (median), noise 1.0")
    for name in TARGETS:
        for kind, memory_rate in KINDS:
            shares = [
                np.median([results[kind, memory_rate, name, where, 1.0, seed][2] for seed in range(SEEDS)])
                for where in WHERE
            ]
            print(f"{name:>9}  {label(kind, memory_rate):<20}" + "".join(f"{s:>10.2f}" for s in shares))

    print(f"\nRandom labels, no noise: share on the newest 3 bits after {DRIFT_STEPS} steps (median; 0.15 at the start)")
    for kind, memory_rate in KINDS:
        if memory_rate > 0:
            shares = [drift[kind, memory_rate, None, "newest", 0.0, seed, DRIFT_STEPS][2] for seed in range(SEEDS)]
            print(f"  {label(kind, memory_rate):<20}{np.median(shares):.2f}")

    inner, free_rate, shared_rate, oldest, newest = first.T
    print(f"\nRandom labels, at {FIRST_STEP_SEEDS} initializations, gradient averaged over {FIRST_STEP_SAMPLES} inputs")
    print(f"  descent direction has a negative inner product with W: {np.sum(inner < 0)} initializations")
    print("  rate of change of the share on the newest 3 bits along it, per unit step:")
    print(f"    step on W: at most {np.abs(free_rate).max():.4f} in size")
    print(f"    step on A and u: median {np.median(shared_rate):.2f}, positive in {np.sum(shared_rate > 0)} initializations")
    print("  relative rate of change of the squared input weight, step on A and u (median):")
    print(f"    oldest bit {np.median(oldest):.2f}, newest bit {np.median(newest):.2f};"
          f" the oldest falls faster in {np.sum(oldest < newest)} initializations")


if __name__ == "__main__":
    main()
