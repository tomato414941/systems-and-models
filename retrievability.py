"""How easily information about one bit can be read back from many bits.

One fair bit X is spread over N bits in three ways:

- shared: N - 1 independent fair bits and their parity with X
- head:   the head of boundary_information.py after N flips; a fragment is
          the head together with k of the surroundings bits
- copies: N copies of X, each flipped independently with probability 0.1

For each, the script computes exactly how much a fragment of k bits tells
about X. By symmetry every fragment of the same size gives the same value, so
the first k bits are used. It then rewrites the shared bits as running
parities, a reversible change of variables that mixes the bits, and shows that
one of the new variables alone determines X.
"""

import numpy as np

N = 20
HEAD_FLIP = 0.05
COPY_NOISE = 0.1
FRAGMENTS = (0, 1, 2, 5, 10, 15, 19, 20)


def mutual_information(prob, x, y):
    """I(X; Y) in bits, where x and y are integer codes for each state."""
    joint = np.bincount(y * 2 + x, weights=prob, minlength=2 * (y.max() + 1))
    joint = joint.reshape(-1, 2)
    px = joint.sum(axis=0)
    py = joint.sum(axis=1, keepdims=True)
    nonzero = joint > 0
    ratio = joint[nonzero] / (py * px)[nonzero]
    return float(np.sum(joint[nonzero] * np.log2(ratio)))


def bits(value):
    """Round values within floating-point error of zero to zero for printing."""
    return 0.0 if abs(value) < 1e-9 else value


def popcount(values):
    count = np.zeros_like(values)
    rest = values.copy()
    while rest.any():
        count += rest & 1
        rest >>= 1
    return count


def low_bits(values, k):
    return values & ((1 << k) - 1)


def shared_curve():
    index = np.arange(2**N)
    x, others = index & 1, index >> 1  # others: N - 1 fair bits
    prob = np.full(index.size, 2.0**-N)
    last = x ^ (popcount(others) & 1)
    curve = {}
    for k in FRAGMENTS:
        code = low_bits(others, k) if k < N else others | (last << (N - 1))
        curve[k] = mutual_information(prob, x, code)
    return curve, prob, x, others, last


def biased_states(flip):
    """States (X, N biased bits) and their probabilities."""
    index = np.arange(2 ** (N + 1))
    x, noise = index & 1, index >> 1
    ones = popcount(noise)
    prob = 0.5 * flip**ones * (1 - flip) ** (N - ones)
    return prob, x, noise, ones


def head_curve():
    prob, x, surroundings, ones = biased_states(HEAD_FLIP)
    head = x ^ (ones & 1)
    return {
        k: mutual_information(prob, x, head | (low_bits(surroundings, k) << 1))
        for k in FRAGMENTS
    }


def copies_curve():
    prob, x, noise, _ = biased_states(COPY_NOISE)
    curve = {}
    for k in FRAGMENTS:
        mask = (1 << k) - 1
        curve[k] = mutual_information(prob, x, low_bits(noise, k) ^ (x * mask))
    return curve


def main():
    shared, prob, x, others, last = shared_curve()
    curves = {
        "shared (k bits)": shared,
        "head (head and k bits)": head_curve(),
        "copies (k bits)": copies_curve(),
    }
    print(f"Information about X in bits, N = {N}")
    print("k".rjust(26) + "".join(f"{k:>7}" for k in FRAGMENTS))
    for name, curve in curves.items():
        print(f"{name:>26}" + "".join(f"{bits(curve[k]):>7.3f}" for k in FRAGMENTS))

    shared_bits = [(others >> i) & 1 for i in range(N - 1)] + [last]
    best_single = max(mutual_information(prob, x, bit) for bit in shared_bits)
    running = np.zeros_like(x)
    for bit in shared_bits:
        running = running ^ bit
    print(f"\nshared: best single original bit {best_single:.3f}")
    print(f"shared: running parity of all {N} bits {mutual_information(prob, x, running):.3f}")


if __name__ == "__main__":
    main()
