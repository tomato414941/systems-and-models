"""SGD steps to learn sparse functions of bits, and the leap of each function.

The learner is the network of learning_to_read.py: a two-layer ReLU network
with random hidden biases, trained by stochastic gradient descent on fresh
samples with the logistic loss. It sees N bits in {-1, +1} and must output
X = f(bits), where f uses at most bits 0 to 4:

- majority: the majority of bits 0, 1, 2
- parity:   the product of bits 0, 1, 2
- mixed:    the majority of bit 0, bit 1 and the product of bits 2, 3, 4

For each target the script first computes exactly

- the partial information plot: the most information about X held by any k
  of the bits
- the leaps: starting from no bits, the fewest further bits that together add
  information about X, taken group by group until X is determined

It then reports the training steps until the test accuracy first reaches each
level in LEVELS, for each N in SIZES, and the exponent a of a least-squares fit
steps ~ N^a. The first layer learns at the rate RATE * N_REF / N, so that one
step moves the input of a hidden unit by about the same amount for every N;
at N = N_REF this is the training of learning_to_read.py. A second table keeps
the first-layer rate at RATE for every N.

Last, for the parity, it compares the samples the network uses with those
used by two methods that store every sample: hypothesis elimination, which
keeps the sets of 3 bits consistent with all samples so far, and Gaussian
elimination over GF(2), which finds the product of any set of bits.
"""

import itertools
import math

import numpy as np

WIDTH = 128
BATCH = 32
RATE = 0.1
N_REF = 20
LEVELS = (0.7, 0.95)
SIZES = (20, 40, 80, 160)
TEST = 2000
MAX_STEPS = 400_000
SEEDS = 5
ELIMINATION_RUNS = 100


def majority(bits):
    return np.sign(bits[:, 0] + bits[:, 1] + bits[:, 2])


def parity(bits):
    return bits[:, 0] * bits[:, 1] * bits[:, 2]


def mixed(bits):
    return np.sign(bits[:, 0] + bits[:, 1] + bits[:, 2] * bits[:, 3] * bits[:, 4])


TARGETS = {"majority": (majority, 3), "parity": (parity, 3), "mixed": (mixed, 5)}


def binary_entropy(p):
    p = np.clip(p, 1e-300, 1.0)
    q = np.clip(1.0 - p, 1e-300, 1.0)
    return -(p * np.log2(p) + q * np.log2(q))


def information(states, x, subset):
    """I(X; the bits in subset) in bits, with all states equally likely."""
    if not subset:
        return 0.0
    key = (states[:, list(subset)] > 0) @ (1 << np.arange(len(subset)))
    groups = 1 << len(subset)
    total = np.bincount(key, minlength=groups)
    ones = np.bincount(key, weights=x > 0, minlength=groups)
    seen = total > 0
    conditional = np.sum(total[seen] / len(x) * binary_entropy(ones[seen] / total[seen]))
    return float(binary_entropy(np.mean(x > 0)) - conditional)


def exact_states(f, used):
    states = np.array(list(itertools.product((-1.0, 1.0), repeat=used)))
    return states, f(states)


def partial_information_plot(states, x):
    used = states.shape[1]
    return [
        max(information(states, x, s) for s in itertools.combinations(range(used), k))
        for k in range(used + 1)
    ]


def leaps(states, x):
    """Sizes of the groups of bits that must be found together to learn more."""
    used = states.shape[1]
    full = information(states, x, tuple(range(used)))
    found, known, sizes = (), 0.0, []
    while known < full - 1e-9:
        rest = [i for i in range(used) if i not in found]
        for size in range(1, len(rest) + 1):
            gains = {g: information(states, x, found + g) for g in itertools.combinations(rest, size)}
            group = max(gains, key=gains.get)
            if gains[group] > known + 1e-9:
                found, known = found + group, gains[group]
                sizes.append(size)
                break
    return sizes


def steps_to_levels(f, n, seed, scaled=True):
    """Training steps until test accuracy first reaches each level (None if never)."""
    rng = np.random.default_rng(seed)
    first_rate = RATE * N_REF / n if scaled else RATE
    w1 = rng.standard_normal((n, WIDTH)) / np.sqrt(n)
    b1 = rng.standard_normal(WIDTH)
    w2 = rng.standard_normal(WIDTH) / np.sqrt(WIDTH)
    b2 = 0.0
    test_in = rng.choice((-1.0, 1.0), (TEST, n))
    test_out = f(test_in)
    reached = {}
    next_check = 1
    for step in range(1, MAX_STEPS + 1):
        inputs = rng.choice((-1.0, 1.0), (BATCH, n))
        targets = f(inputs)
        hidden = np.maximum(inputs @ w1 + b1, 0.0)
        margin = targets * (hidden @ w2 + b2)
        # gradient of log(1 + exp(-margin)) with respect to the output
        grad_out = -targets / (1.0 + np.exp(margin)) / BATCH
        grad_hidden = np.outer(grad_out, w2) * (hidden > 0)
        w2 -= RATE * hidden.T @ grad_out
        b2 -= RATE * grad_out.sum()
        w1 -= first_rate * inputs.T @ grad_hidden
        b1 -= RATE * grad_hidden.sum(axis=0)
        if step == next_check:
            # check about every 2% of the steps so far
            next_check = max(step + 1, math.ceil(step * 1.02))
            out = np.maximum(test_in @ w1 + b1, 0.0) @ w2 + b2
            accuracy = np.mean(np.sign(out) == test_out)
            for level in LEVELS:
                if level not in reached and accuracy >= level:
                    reached[level] = step
            if len(reached) == len(LEVELS):
                break
    return [reached.get(level) for level in LEVELS]


def median_or_none(values):
    return None if None in values else float(np.median(values))


def measure(names, scaled):
    """Median steps to each level, by target and N; prints every run."""
    medians = {}
    for name in names:
        f, _ = TARGETS[name]
        for n in SIZES:
            runs = [steps_to_levels(f, n, seed, scaled) for seed in range(SEEDS)]
            medians[name, n] = [median_or_none([r[i] for r in runs]) for i in range(len(LEVELS))]
            text = "   ".join(
                f"{level}: " + ", ".join("-" if r[i] is None else str(r[i]) for r in runs)
                for i, level in enumerate(LEVELS)
            )
            print(f"{name:>9}  N = {n:>3}   {text}")
    return medians


def print_medians(names, medians):
    print("   target  level" + "".join(f"{f'N = {n}':>10}" for n in SIZES) + "         a")
    for name in names:
        for i, level in enumerate(LEVELS):
            row = [medians[name, n][i] for n in SIZES]
            cells = "".join(f"{'-' if v is None else f'{v:.0f}':>10}" for v in row)
            if None in row:
                exponent = "-"
            else:
                exponent = f"{np.polyfit(np.log(SIZES), np.log(row), 1)[0]:.2f}"
            print(f"{name:>9}  {level:>5}{cells}{exponent:>10}")


def hypothesis_elimination(n, rng):
    """Samples until one set of 3 bits is consistent with all samples."""
    sets = np.array(list(itertools.combinations(range(n), 3)))
    alive = np.ones(len(sets), dtype=bool)
    count = 0
    while alive.sum() > 1:
        bits = rng.choice((-1, 1), n)
        alive &= bits[sets].prod(axis=1) == bits[0] * bits[1] * bits[2]
        count += 1
    return count


def gaussian_elimination(n, rng):
    """Samples until their bit patterns span GF(2)^n, which fixes any product."""
    basis = {}
    count = 0
    while len(basis) < n:
        row = sum(int(b) << i for i, b in enumerate(rng.integers(0, 2, n)))
        count += 1
        while row:
            lead = row.bit_length() - 1
            if lead not in basis:
                basis[lead] = row
                break
            row ^= basis[lead]
    return count


def main():
    print("Information about X in bits, from the best k bits, and the leaps")
    for name, (f, used) in TARGETS.items():
        states, x = exact_states(f, used)
        curve = " ".join(f"{v:.3f}" for v in partial_information_plot(states, x))
        print(f"{name:>9}: k = 0..{used}: {curve}   leaps {leaps(states, x)}")

    print(f"\nTraining steps until test accuracy reaches each level ({SEEDS} seeds)")
    medians = measure(TARGETS, scaled=True)
    print("\nMedian steps, and the exponent a of steps ~ N^a")
    print_medians(TARGETS, medians)

    print(f"\nFirst-layer rate {RATE} for every N")
    fixed = measure(("majority", "parity"), scaled=False)
    print_medians(("majority", "parity"), fixed)

    print(f"\nSamples used to learn the parity (eliminations: mean of {ELIMINATION_RUNS} runs)")
    print("     N  log2 C(N, 3)  hypothesis elimination  Gaussian elimination  network (median)")
    rng = np.random.default_rng(0)
    for n in SIZES:
        hypothesis = np.mean([hypothesis_elimination(n, rng) for _ in range(ELIMINATION_RUNS)])
        gaussian = np.mean([gaussian_elimination(n, rng) for _ in range(ELIMINATION_RUNS)])
        network = medians["parity", n][-1] * BATCH
        bits = math.log2(math.comb(n, 3))
        print(f"{n:>6}  {bits:>12.1f}  {hypothesis:>22.1f}  {gaussian:>20.1f}  {network:>16.0f}")


if __name__ == "__main__":
    main()
