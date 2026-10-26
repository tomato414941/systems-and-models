"""Whether the subsystems of a system can be found from how its variables are coupled.

Twelve variables form three groups of four. Every pair within a group is
coupled with strength 1 and every pair from different groups with strength
EPS. The state relaxes by x_next = P x with P = I - H * L, where L is the graph
Laplacian of these couplings.

The script compares the original variables with variables mixed by a random
rotation Q (x' = Q x, so P' = Q P Q^T), a reversible change of description.
"""

import itertools

import numpy as np

GROUPS, SIZE = 3, 4
N = GROUPS * SIZE
EPS = 0.01
H = 0.05


def dynamics():
    labels = np.repeat(np.arange(GROUPS), SIZE)
    coupling = np.where(labels[:, None] == labels[None, :], 1.0, EPS)
    np.fill_diagonal(coupling, 0.0)
    laplacian = np.diag(coupling.sum(axis=1)) - coupling
    return np.eye(N) - H * laplacian, labels


def timescales(p):
    """Timescales -1 / log(eigenvalue), slowest first; a conserved mode is inf."""
    eigenvalues = np.sort(np.linalg.eigvalsh(p))[::-1]
    conserved = np.abs(eigenvalues - 1.0) < 1e-12
    with np.errstate(divide="ignore"):
        tau = -1.0 / np.log(np.where(conserved, 1.0, eigenvalues))
    return np.where(conserved, np.inf, tau)


def balanced_partitions():
    """All ways to split the N variables into GROUPS unlabeled groups of SIZE."""

    def split(rest):
        if not rest:
            yield []
            return
        first, others = rest[0], rest[1:]
        for chosen in itertools.combinations(others, SIZE - 1):
            group = (first, *chosen)
            remaining = [v for v in others if v not in chosen]
            for tail in split(remaining):
                yield [group, *tail]

    for groups in split(list(range(N))):
        labels = np.empty(N, dtype=int)
        for g, members in enumerate(groups):
            labels[list(members)] = g
        yield labels


def weakest_grouping(p):
    """The smallest between / within coupling ratio over all balanced groupings."""
    return min(coupling_ratio(p, labels) for labels in balanced_partitions())


def coupling_ratio(p, labels):
    """Mean |entry| between groups divided by mean |entry| within groups."""
    off_diagonal = ~np.eye(N, dtype=bool)
    same = (labels[:, None] == labels[None, :]) & off_diagonal
    other = labels[:, None] != labels[None, :]
    return np.abs(p[other]).mean() / np.abs(p[same]).mean()


def spectral_groups(p, rng, restarts=50):
    """Group the variables by k-means on the slowest GROUPS eigenvectors."""
    eigenvalues, vectors = np.linalg.eigh(p)
    slow = vectors[:, np.argsort(eigenvalues)[::-1][:GROUPS]]
    best, best_cost = None, np.inf
    for _ in range(restarts):
        centers = slow[rng.choice(N, GROUPS, replace=False)]
        for _ in range(100):
            labels = ((slow[:, None, :] - centers[None]) ** 2).sum(-1).argmin(1)
            new = np.array(
                [slow[labels == g].mean(0) if np.any(labels == g) else centers[g] for g in range(GROUPS)]
            )
            if np.allclose(new, centers):
                break
            centers = new
        cost = ((slow - centers[labels]) ** 2).sum()
        if cost < best_cost:
            best, best_cost = labels, cost
    return best


def same_partition(a, b):
    pairs = set(zip(a.tolist(), b.tolist()))
    return len(pairs) == len(set(a.tolist())) == len(set(b.tolist()))


def main():
    rng = np.random.default_rng(0)
    p, labels = dynamics()
    q, _ = np.linalg.qr(rng.standard_normal((N, N)))
    mixed = q @ p @ q.T

    for name, matrix in (("original", p), ("mixed", mixed)):
        tau = timescales(matrix)
        slow = ", ".join("inf" if np.isinf(t) else f"{t:.1f}" for t in tau[:GROUPS])
        print(f"{name:>8}: slowest {GROUPS} timescales {slow}; next {tau[GROUPS]:.2f}")

    print(f"\noriginal: between / within coupling for the true groups {coupling_ratio(p, labels):.3f}")
    found = spectral_groups(p, rng)
    print(f"original: grouping by slow eigenvectors equals the true groups: {same_partition(found, labels)}")
    found_mixed = spectral_groups(mixed, rng)
    print(f"   mixed: between / within coupling for the grouping found {coupling_ratio(mixed, found_mixed):.3f}")
    count = sum(1 for _ in balanced_partitions())
    print(f"\nsmallest between / within coupling over all {count} groupings into {GROUPS} groups of {SIZE}")
    print(f"original: {weakest_grouping(p):.3f}")
    print(f"   mixed: {weakest_grouping(mixed):.3f}")


if __name__ == "__main__":
    main()
