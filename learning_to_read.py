"""SGD steps a two-layer network needs to decode one bit, by how the bit is encoded.

The network sees N bits in {-1, +1} and must output X in {-1, +1}. It is a
two-layer ReLU network trained by stochastic gradient descent on fresh samples
with the logistic loss. Two encodings of X are compared:

- repetition: every input bit is X, flipped with probability COPY_NOISE
- parity:     the input bits are independent and fair, and X is the product
              of a hidden set of K of them; any K - 1 of those bits tell
              nothing about X

For each case the script reports the number of training steps until the test
accuracy first reaches TARGET. The hidden biases start random; the last table
repeats two parity cases with hidden biases that start at zero. Without a
bias, a ReLU unit max(w.x, 0) = (w.x + |w.x|) / 2 is a linear part plus an
even function of x, so at the start it has no correlation with a parity of an
odd number (3 or more) of the bits.
"""

import math
import sys

import numpy as np

N = 20
COPY_NOISE = 0.1
WIDTH = 128
BATCH = 32
RATE = 0.1
TARGET = 0.95
CHECK_EVERY = 20
MAX_STEPS = 200_000
SEEDS = 5


def repetition_task(rng, size):
    x = rng.choice((-1.0, 1.0), size)
    flips = np.where(rng.random((size, N)) < COPY_NOISE, -1.0, 1.0)
    return x[:, None] * flips, x


def parity_task(hidden):
    def sample(rng, size):
        bits = rng.choice((-1.0, 1.0), (size, N))
        return bits, bits[:, hidden].prod(axis=1)

    return sample


def steps_to_learn(task, seed, random_bias=True):
    """Training steps until test accuracy reaches TARGET, or None."""
    rng = np.random.default_rng(seed)
    w1 = rng.standard_normal((N, WIDTH)) / np.sqrt(N)
    b1 = rng.standard_normal(WIDTH) if random_bias else np.zeros(WIDTH)
    w2 = rng.standard_normal(WIDTH) / np.sqrt(WIDTH)
    b2 = 0.0
    test_in, test_out = task(rng, 2000)
    for step in range(1, MAX_STEPS + 1):
        inputs, targets = task(rng, BATCH)
        hidden = np.maximum(inputs @ w1 + b1, 0.0)
        margin = targets * (hidden @ w2 + b2)
        # gradient of log(1 + exp(-margin)) with respect to the output
        grad_out = -targets / (1.0 + np.exp(margin)) / BATCH
        grad_hidden = np.outer(grad_out, w2) * (hidden > 0)
        w2 -= RATE * hidden.T @ grad_out
        b2 -= RATE * grad_out.sum()
        w1 -= RATE * inputs.T @ grad_hidden
        b1 -= RATE * grad_hidden.sum(axis=0)
        if step % CHECK_EVERY == 0:
            out = np.maximum(test_in @ w1 + b1, 0.0) @ w2 + b2
            if np.mean(np.sign(out) == test_out) >= TARGET:
                return step
    return None


def report(name, task, random_bias=True, choice_bits=None):
    steps = [steps_to_learn(task, seed, random_bias) for seed in range(SEEDS)]
    reached = [s for s in steps if s is not None]
    median = f"{np.median(reached):.0f}" if len(reached) == len(steps) else "-"
    text = ", ".join("not reached" if s is None else str(s) for s in steps)
    bits = "" if choice_bits is None else f"   bits to name the hidden set {choice_bits:.1f}"
    print(f"{name:>12}: median {median:>6}   ({text}){bits}")


def main():
    cases = [("repetition", repetition_task, None)]
    cases += [
        (f"parity of {k}", parity_task(np.arange(k)), np.log2(math.comb(N, k)))
        for k in (1, 2, 3, 4, 5)
    ]
    selected = sys.argv[1:] or [name for name, _, _ in cases] + ["zero bias"]
    print(f"Steps until test accuracy {TARGET} (N = {N}, {SEEDS} seeds, limit {MAX_STEPS})")
    for name, task, bits in cases:
        if name in selected:
            report(name, task, choice_bits=bits)
    if "zero bias" in selected:
        print("\nHidden biases starting at zero")
        for k in (3, 4):
            report(f"parity of {k}", parity_task(np.arange(k)), random_bias=False)


if __name__ == "__main__":
    main()
