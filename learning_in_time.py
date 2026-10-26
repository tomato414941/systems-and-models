"""How much experience a reader with memory needs, when the clues are spread over time.

The reader sees one bit in {-1, +1} per time step, b_1, ..., b_N, and after the
last one must output X = f(the bits at some time points). The targets are
those of learning_leaps.py:

- majority: the majority of 3 time points
- parity:   the product of 3 time points
- mixed:    the majority of the first of 5 time points, the second, and the
            product of the other three

In every case the reader is the network of learning_leaps.py (a two-layer ReLU
network trained by stochastic gradient descent on fresh samples with the
logistic loss, its first layer at the rate RATE * N_REF / N), reading a memory
of the sequence. Two kinds of memory are compared.

A fading memory keeps the bit seen k steps before the end at strength RHO**k,
each in its own direction, orthogonal to the others. The first layer of the
network starts from independent Gaussian weights, so its training is the same
in distribution after any rotation of its input. This reader therefore learns
as the network would on the bits multiplied by RHO**k, and the script computes
it that way. With RHO = 1 the memory is a delay line, and reading in time is
reading in space. The first table puts the three time points of majority and
parity k, k + 1 and k + 2 steps before the end of N = 20 steps.

A learned memory is a recurrent network h_t = tanh(h_{t-1} A + b_t u + c) of
HIDDEN units, started from h_0 = 0, an orthogonal A, a unit vector u and c = 0,
and trained together with the reading network by backpropagation through time
at the rate MEMORY_RATE * N_REF / N. The second table compares it with the
network that sees all N bits at once (a window), for each N in SIZES. The time
points are spread evenly from the first step to the last; "recent" is the
parity of the last three time points of mixed, which lie in the later half of
the steps. The table reports the training steps until the test accuracy first
reaches each level in LEVELS and the exponent a of a least-squares fit
steps ~ N^a.

Last, it reports how well the learned memory keeps each past bit before any
training: the R^2 of the best linear readout of the bit seen k steps before the
end from the last state, averaged over the initial memories of the seeds.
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
N_REF = 20
TEST = 2000
SEEDS = 5
MAX_STEPS = 400_000

FADING_N = 20
RHOS = (1.0, 0.9, 0.8)
LAGS = (0, 4, 8, 12)

HIDDEN = 64
MEMORY_RATE = 0.01
SIZES = (10, 20, 40)
LEVELS = (0.7, 0.95)
SPREAD = ("majority", "parity", "mixed", "recent")
CURVE_SAMPLES = 10_000


def target(name, positions):
    def f(bits):
        r = bits[:, positions]
        if name == "majority":
            return np.sign(r[:, 0] + r[:, 1] + r[:, 2])
        if name in ("parity", "recent"):
            return r[:, 0] * r[:, 1] * r[:, 2]
        return np.sign(r[:, 0] + r[:, 1] + r[:, 2] * r[:, 3] * r[:, 4])

    return f


def spread_positions(name, n):
    """Time points spread evenly from the first step (0) to the last (n - 1)."""
    if name == "recent":
        return spread_positions("mixed", n)[2:]
    count = 5 if name == "mixed" else 3
    return [int(p) for p in np.linspace(0, n - 1, count).round()]


def initial_parameters(rng, size, learned):
    """Weights of the reading network, then those of the memory if it is learned."""
    w1 = rng.standard_normal((size, WIDTH)) / np.sqrt(size)
    b1 = rng.standard_normal(WIDTH)
    w2 = rng.standard_normal(WIDTH) / np.sqrt(WIDTH)
    if not learned:
        return w1, b1, w2, None
    a, _ = np.linalg.qr(rng.standard_normal((HIDDEN, HIDDEN)))
    u = rng.standard_normal(HIDDEN)
    u /= np.linalg.norm(u)
    return w1, b1, w2, (a, u, np.zeros(HIDDEN))


def memory_states(bits, memory):
    a, u, c = memory
    drive = bits[:, :, None] * u + c
    hs = [np.zeros((len(bits), HIDDEN))]
    for t in range(bits.shape[1]):
        hs.append(np.tanh(hs[-1] @ a + drive[:, t]))
    return hs


def steps_to_levels(f, n, seed, levels, scale=None):
    """Training steps until test accuracy first reaches each level (None if never).

    With scale, the network reads the bits multiplied by scale. Without it, the
    network reads the last state of a learned recurrent memory.
    """
    rng = np.random.default_rng(seed)
    learned = scale is None
    w1, b1, w2, memory = initial_parameters(rng, HIDDEN if learned else n, learned)
    b2 = 0.0

    def read(bits):
        return memory_states(bits, memory)[-1] if learned else bits * scale

    test_bits = rng.choice((-1.0, 1.0), (TEST, n))
    test_out = f(test_bits)
    reached = {}
    next_check = 1
    for step in range(1, MAX_STEPS + 1):
        bits = rng.choice((-1.0, 1.0), (BATCH, n))
        targets = f(bits)
        if learned:
            hs = memory_states(bits, memory)
            final = hs[-1]
        else:
            final = bits * scale
        hidden = np.maximum(final @ w1 + b1, 0.0)
        margin = targets * (hidden @ w2 + b2)
        # gradient of log(1 + exp(-margin)) with respect to the output
        grad_out = -targets / (1.0 + np.exp(margin)) / BATCH
        grad_hidden = np.outer(grad_out, w2) * (hidden > 0)
        grad_final = grad_hidden @ w1.T
        w2 -= RATE * hidden.T @ grad_out
        b2 -= RATE * grad_out.sum()
        w1 -= RATE * N_REF / n * final.T @ grad_hidden
        b1 -= RATE * grad_hidden.sum(axis=0)
        if learned:
            # backpropagation through time
            a, u, c = memory
            grads = []
            grad_h = grad_final
            for t in range(n, 0, -1):
                grad_pre = grad_h * (1.0 - hs[t] ** 2)
                grads.append(grad_pre)
                grad_h = grad_pre @ a.T
            grads = np.stack(grads[::-1]).reshape(-1, HIDDEN)
            before = np.stack(hs[:-1]).reshape(-1, HIDDEN)
            memory_rate = MEMORY_RATE * N_REF / n
            a -= memory_rate * before.T @ grads
            u -= memory_rate * bits.T.reshape(-1) @ grads
            c -= memory_rate * grads.sum(axis=0)
        if step == next_check:
            # check about every 2% of the steps so far
            next_check = max(step + 1, math.ceil(step * 1.02))
            out = np.maximum(read(test_bits) @ w1 + b1, 0.0) @ w2 + b2
            accuracy = np.mean(np.sign(out) == test_out)
            for level in levels:
                if level not in reached and accuracy >= level:
                    reached[level] = step
            if len(reached) == len(levels):
                break
    return [reached.get(level) for level in levels]


def fading_run(name, rho, lag, seed):
    positions = [FADING_N - 1 - lag - i for i in range(3)]
    scale = rho ** np.arange(FADING_N - 1, -1, -1.0)
    return steps_to_levels(target(name, positions), FADING_N, seed, (0.95,), scale)[0]


def spread_run(memory, name, n, seed):
    scale = np.ones(n) if memory == "window" else None
    return steps_to_levels(target(name, spread_positions(name, n)), n, seed, LEVELS, scale)


def memory_curve(n, seed):
    """R^2 of the best linear readout of each past bit from the initial learned memory."""
    _, _, _, memory = initial_parameters(np.random.default_rng(seed), HIDDEN, True)
    bits = np.random.default_rng(SEEDS + seed).choice((-1.0, 1.0), (2 * CURVE_SAMPLES, n))
    last = memory_states(bits, memory)[-1]
    design = np.hstack([last, np.ones((len(last), 1))])
    fit, check = slice(0, CURVE_SAMPLES), slice(CURVE_SAMPLES, None)
    curve = []
    for lag in range(n):
        y = bits[:, n - 1 - lag]
        coef, *_ = np.linalg.lstsq(design[fit], y[fit], rcond=None)
        curve.append(1.0 - np.mean((design[check] @ coef - y[check]) ** 2))
    return curve


def median_or_none(values):
    return None if None in values else float(np.median(values))


def cell(value):
    return "-" if value is None else f"{value:.0f}"


def main():
    with Pool() as pool:
        fading_jobs = [
            (name, rho, lag, seed)
            for name in ("majority", "parity")
            for rho in RHOS
            for lag in LAGS
            for seed in range(SEEDS)
        ]
        # the longest runs first, so that no worker is left with them at the end
        spread_jobs = [
            (memory, name, n, seed)
            for n in reversed(SIZES)
            for memory in ("learned", "window")
            for name in SPREAD
            for seed in range(SEEDS)
        ]
        curve_jobs = [(n, seed) for n in SIZES for seed in range(SEEDS)]
        spread = dict(zip(spread_jobs, pool.starmap(spread_run, spread_jobs, chunksize=1)))
        fading = dict(zip(fading_jobs, pool.starmap(fading_run, fading_jobs, chunksize=1)))
        curves = dict(zip(curve_jobs, pool.starmap(memory_curve, curve_jobs)))

    print(f"Fading memory, N = {FADING_N}: steps until test accuracy 0.95 ({SEEDS} seeds),")
    print("for the time points k, k + 1, k + 2 steps before the end")
    for name in ("majority", "parity"):
        for rho in RHOS:
            for lag in LAGS:
                runs = [fading[name, rho, lag, seed] for seed in range(SEEDS)]
                text = ", ".join(cell(r) for r in runs)
                print(f"{name:>9}  RHO = {rho:.1f}  k = {lag:>2}   {text}")
    print("\nMedian steps")
    print("   target   RHO" + "".join(f"{f'k = {lag}':>9}" for lag in LAGS) + "   k = 12 / k = 0")
    for name in ("majority", "parity"):
        for rho in RHOS:
            row = [median_or_none([fading[name, rho, lag, s] for s in range(SEEDS)]) for lag in LAGS]
            ratio = "-" if None in row else f"{row[-1] / row[0]:.1f}"
            print(f"{name:>9}   {rho:.1f}" + "".join(f"{cell(v):>9}" for v in row) + f"{ratio:>17}")

    print(f"\nTime points spread over N steps: steps until test accuracy reaches each level ({SEEDS} seeds)")
    for name in SPREAD:
        print(f"{name:>9}: time points " + "; ".join(
            f"N = {n}: " + ", ".join(str(p) for p in spread_positions(name, n)) for n in SIZES
        ))
    for memory in ("window", "learned"):
        for name in SPREAD:
            for n in SIZES:
                runs = [spread[memory, name, n, seed] for seed in range(SEEDS)]
                text = "   ".join(
                    f"{level}: " + ", ".join(cell(r[i]) for r in runs) for i, level in enumerate(LEVELS)
                )
                print(f"{memory:>8}  {name:>9}  N = {n:>2}   {text}")
    print("\nMedian steps, and the exponent a of steps ~ N^a")
    print("  memory     target  level" + "".join(f"{f'N = {n}':>9}" for n in SIZES) + "        a")
    for memory in ("window", "learned"):
        for name in SPREAD:
            for i, level in enumerate(LEVELS):
                row = [median_or_none([spread[memory, name, n, s][i] for s in range(SEEDS)]) for n in SIZES]
                if None in row:
                    exponent = "-"
                else:
                    exponent = f"{np.polyfit(np.log(SIZES), np.log(row), 1)[0]:.2f}"
                cells = "".join(f"{cell(v):>9}" for v in row)
                print(f"{memory:>8}  {name:>9}  {level:>5}{cells}{exponent:>9}")

    print("\nInitial learned memory: R^2 of the best linear readout of the bit seen k steps before the end")
    for n in SIZES:
        mean = np.mean([curves[n, seed] for seed in range(SEEDS)], axis=0)
        print(f"N = {n:>2}, k = 0..{n - 1}: " + " ".join(f"{v:.2f}" for v in mean))


if __name__ == "__main__":
    main()
