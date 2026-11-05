"""How much the RNN of section 11.3 keeps of old bits while it is trained, and
whether its readout learns when the RNN is kept at its initial weights (section
11.7 of invariants.md). Takes about 15 minutes on 8 cores.
"""

import math
import os
from multiprocessing import Pool

# one BLAS thread per worker process; the matrices are small
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np  # noqa: E402

from learning_in_time import (  # noqa: E402
    BATCH,
    HIDDEN,
    MEMORY_RATE,
    N_REF,
    RATE,
    SEEDS,
    TEST,
    initial_parameters,
    memory_states,
    spread_positions,
    target,
)

N = 40
LAGS = (0, 10, 20, 29, 39)
CHECKS = (0, 1000, 3000, 10000, 30000)
CURVE_SAMPLES = 4000
FROZEN_STEPS = 200_000
LEVELS = (0.7, 0.95)


def memory_curve(memory, rng):
    """R^2 of the best linear readout of the bit seen k steps before the end, for k in LAGS."""
    bits = rng.choice((-1.0, 1.0), (2 * CURVE_SAMPLES, N))
    last = memory_states(bits, memory)[-1]
    design = np.hstack([last, np.ones((len(last), 1))])
    fit, check = slice(0, CURVE_SAMPLES), slice(CURVE_SAMPLES, None)
    curve = []
    for lag in LAGS:
        y = bits[:, N - 1 - lag]
        coef, *_ = np.linalg.lstsq(design[fit], y[fit], rcond=None)
        curve.append(1.0 - np.mean((design[check] @ coef - y[check]) ** 2))
    return curve


def train(name, seed, learn_memory, steps, measure=memory_curve):
    """Train the readout, and the RNN if learn_memory, on the target name (random
    labels if None). Returns measure(memory, rng) at each of CHECKS if learn_memory,
    otherwise the steps until validation accuracy first reaches each level and the best
    accuracy."""
    rng = np.random.default_rng(seed)
    w1, b1, w2, memory = initial_parameters(rng, HIDDEN, True)
    b2 = 0.0
    f = None if name is None else target(name, spread_positions(name, N))
    curve_rng = np.random.default_rng(SEEDS + seed)
    curves = {}
    if not learn_memory:
        test_bits = rng.choice((-1.0, 1.0), (TEST, N))
        test_last = memory_states(test_bits, memory)[-1]
        test_out = f(test_bits)
    reached = {}
    best = 0.0
    next_check = 1
    for step in range(steps + 1):
        if learn_memory and step in CHECKS:
            curves[step] = measure(memory, curve_rng)
        if step == steps:
            break
        bits = rng.choice((-1.0, 1.0), (BATCH, N))
        targets = rng.choice((-1.0, 1.0), BATCH) if f is None else f(bits)
        hs = memory_states(bits, memory)
        final = hs[-1]
        hidden = np.maximum(final @ w1 + b1, 0.0)
        margin = targets * (hidden @ w2 + b2)
        # gradient of log(1 + exp(-margin)) with respect to the output
        grad_out = -targets / (1.0 + np.exp(margin)) / BATCH
        grad_hidden = np.outer(grad_out, w2) * (hidden > 0)
        grad_final = grad_hidden @ w1.T
        w2 -= RATE * hidden.T @ grad_out
        b2 -= RATE * grad_out.sum()
        w1 -= RATE * N_REF / N * final.T @ grad_hidden
        b1 -= RATE * grad_hidden.sum(axis=0)
        if learn_memory:
            # backpropagation through time, as in learning_in_time.py
            a, u, c = memory
            grads = []
            grad_h = grad_final
            for t in range(N, 0, -1):
                grad_pre = grad_h * (1.0 - hs[t] ** 2)
                grads.append(grad_pre)
                grad_h = grad_pre @ a.T
            grads = np.stack(grads[::-1]).reshape(-1, HIDDEN)
            before = np.stack(hs[:-1]).reshape(-1, HIDDEN)
            memory_rate = MEMORY_RATE * N_REF / N
            a -= memory_rate * before.T @ grads
            u -= memory_rate * bits.T.reshape(-1) @ grads
            c -= memory_rate * grads.sum(axis=0)
        elif step + 1 == next_check:
            # check about every 2% of the steps so far
            next_check = max(step + 2, math.ceil((step + 1) * 1.02))
            out = np.maximum(test_last @ w1 + b1, 0.0) @ w2 + b2
            best = max(best, np.mean(np.sign(out) == test_out))
            for level in LEVELS:
                if level not in reached and best >= level:
                    reached[level] = step + 1
            if len(reached) == len(LEVELS):
                break
    if learn_memory:
        return curves
    return [reached.get(level) for level in LEVELS], best


def main():
    curve_jobs = [(name, seed, True, CHECKS[-1]) for name in (None, "parity") for seed in range(SEEDS)]
    frozen_jobs = [(name, seed, False, FROZEN_STEPS) for name in ("parity", "majority") for seed in range(SEEDS)]
    jobs = frozen_jobs + curve_jobs
    with Pool() as pool:
        results = dict(zip(jobs, pool.starmap(train, jobs, chunksize=1)))

    print(f"N = {N}. R^2 of the best linear readout of the bit seen k steps before the end,")
    print(f"while the RNN and readout are trained (mean of {SEEDS} seeds)")
    for name in (None, "parity"):
        print(f"  {'random labels' if name is None else name}, k = {', '.join(map(str, LAGS))}")
        for check in CHECKS:
            mean = np.mean([results[name, seed, True, CHECKS[-1]][check] for seed in range(SEEDS)], axis=0)
            print(f"    step {check:>6}: " + " ".join(f"{v:>5.2f}" for v in mean))

    print(f"\nRNN kept at its initial weights: steps until validation accuracy {LEVELS[0]} / {LEVELS[1]},")
    print(f"and the best accuracy in {FROZEN_STEPS} steps")
    for name in ("parity", "majority"):
        runs = [results[name, seed, False, FROZEN_STEPS] for seed in range(SEEDS)]
        cells = ", ".join(" / ".join("-" if s is None else str(s) for s in r[0]) + f" ({r[1]:.2f})" for r in runs)
        print(f"  {name:>9}: {cells}")


if __name__ == "__main__":
    main()
