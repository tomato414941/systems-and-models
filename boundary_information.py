"""Where the information about one event goes when a boundary moves.

A head H memorizes one fair bit X. At each step the surroundings flip H with
probability p: H <- H xor B_i, where B_i is a fresh surroundings bit that is 1
with probability p. This update is reversible, so the whole state
(H, M, B_1, ..., B_n) always determines X. In the second case, a notebook M
receives a copy of X at the start and does not change afterwards.

All quantities are computed exactly by enumerating the states (X, B_1..B_n).
"""

import numpy as np

P = 0.05
STEPS = (0, 1, 5, 10, 20)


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
    return 0.0 if abs(value) < 1e-12 else value


def binary_entropy(q):
    if q in (0.0, 1.0):
        return 0.0
    return float(-q * np.log2(q) - (1 - q) * np.log2(1 - q))


def states(n):
    """Probabilities, X, the surroundings bits as an integer, and H."""
    index = np.arange(2 ** (n + 1))
    x = index & 1
    surroundings = index >> 1
    ones = np.array([bin(b).count("1") for b in range(2**n)])[surroundings]
    prob = 0.5 * P**ones * (1 - P) ** (n - ones)
    head = (x + ones) % 2
    return prob, x, surroundings, head


def main():
    print(f"Surroundings flip the head with probability {P} per step")
    print(
        "\nsteps  head: inside  outside  closed form"
        "   head+notebook: inside  outside   one surroundings bit"
    )
    for n in STEPS:
        prob, x, surroundings, head = states(n)
        notebook = x
        everything = head + 2 * notebook + 4 * surroundings
        total = mutual_information(prob, x, everything)
        head_only = mutual_information(prob, x, head)
        with_notebook = mutual_information(prob, x, head + 2 * notebook)
        q = (1 - (1 - 2 * P) ** n) / 2
        closed = 1 - binary_entropy(q)
        if n > 0:
            first_bit = surroundings & 1
            one_bit = mutual_information(prob, x, head + 2 * first_bit) - head_only
            one_bit_text = f"{one_bit:.3f}"
        else:
            one_bit_text = "-"
        print(
            f"{n:>5}  {head_only:>12.3f}  {bits(total - head_only):>7.3f}"
            f"  {closed:>11.3f}   {with_notebook:>21.3f}"
            f"  {bits(total - with_notebook):>7.3f}   {one_bit_text:>20}"
        )
        assert abs(total - 1.0) < 1e-9


if __name__ == "__main__":
    main()
