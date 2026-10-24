"""Timescales of a small system that learns while it is driven by input.

The system keeps a fast internal state h and a learned weight w = c * v:

    h_t     = A * h_{t-1} + x_t
    o_t     = c * v_t * h_t
    v_{t+1} = v_t + step * (y_t - o_t) * c * h_t

The inputs x_t are independent standard normal values and the target is
y_t = x_t. With gradient descent, step = eta. With natural gradient, step is
divided by the Fisher information c**2 * E[h**2], so the update of w does not
depend on c.

Two kinds of timescale are compared:
- internal: Lyapunov exponents of the driven state, from products of Jacobians
- external: how fast the output change caused by one changed input dies out
"""

import numpy as np

A = 0.7
EH2 = 1.0 / (1.0 - A**2)  # stationary E[h^2]
W_OPT = 1.0 - A**2  # least-squares weight for the target y = x
DELTA = 1e-3  # size of the input change used to probe memory
TRIALS = 2000
LYAP_STEPS = 200_000
UNUSED_DECAY = 0.9999  # decay factor of a state variable that no output uses
FIT_START = 40  # by this lag the response through h has shrunk by A**40


def step_size(eta, c, natural):
    return eta / (c**2 * EH2) if natural else eta


def weight_rate(eta, c, natural):
    """Approximate decay rate of a weight perturbation per step."""
    return step_size(eta, c, natural) * c**2 * EH2


def lyapunov_exponents(eta, c=1.0, natural=False, unused=False, seed=0):
    """Lyapunov exponents per step of the driven state, largest first."""
    rng = np.random.default_rng(seed)
    s = step_size(eta, c, natural)
    dim = 3 if unused else 2
    burn = 10_000
    x = rng.standard_normal()
    h, v = x, W_OPT / c
    q = np.eye(dim)
    sums = np.zeros(dim)
    for t in range(burn + LYAP_STEPS):
        jac = np.zeros((dim, dim))
        jac[0, 0] = A
        jac[1, 0] = s * c * (x - 2.0 * c * v * h)
        jac[1, 1] = 1.0 - s * c**2 * h**2
        if unused:
            jac[2, 2] = UNUSED_DECAY
        v = v + s * (x - c * v * h) * c * h
        x = rng.standard_normal()
        h = A * h + x
        q, r = np.linalg.qr(jac @ q)
        if t >= burn:
            sums += np.log(np.abs(np.diag(r)))
    return np.sort(sums / LYAP_STEPS)[::-1]


def response(eta, lags, c=1.0, natural=False, unused=False, seed=1):
    """Typical output change caused by changing one input by DELTA.

    Returns the geometric mean over trials of |o'_{t0+k} - o_{t0+k}| / DELTA
    for k = 0..lags, where only x_{t0} differs between the two runs.
    """
    rng = np.random.default_rng(seed)
    s = step_size(eta, c, natural)
    burn = int(10.0 / weight_rate(eta, c, natural)) + 200
    h = np.zeros(TRIALS)
    v = np.full(TRIALS, W_OPT / c)
    z = np.zeros(TRIALS)
    for _ in range(burn):
        x = rng.standard_normal(TRIALS)
        h = A * h + x
        z = UNUSED_DECAY * z + x
        v = v + s * (x - c * v * h) * c * h
    hp, vp = h.copy(), v.copy()
    change = np.empty((lags + 1, TRIALS))
    for k in range(lags + 1):
        x = rng.standard_normal(TRIALS)
        xp = x + DELTA if k == 0 else x
        h = A * h + x
        hp = A * hp + xp
        if unused:
            z = UNUSED_DECAY * z + x
        o = c * v * h
        op = c * vp * hp
        change[k] = np.abs(op - o) / DELTA
        v = v + s * (x - o) * c * h
        vp = vp + s * (xp - op) * c * hp
    return np.exp(np.mean(np.log(change), axis=1))


def fitted_timescale(typical, stop):
    """Timescale of the exponential decay of the response after FIT_START."""
    lags = np.arange(FIT_START, stop)
    slope = np.polyfit(lags, np.log(typical[FIT_START:stop]), 1)[0]
    return -1.0 / slope


def slow_timescales(eta, c=1.0, natural=False):
    """Slow timescale from the Lyapunov exponents and from the outputs."""
    tau_lyap = -1.0 / lyapunov_exponents(eta, c, natural)[0]
    stop = FIT_START + max(20, int(4 * tau_lyap))
    typical = response(eta, stop, c, natural)
    return tau_lyap, fitted_timescale(typical, stop)


def main():
    tau_h = -1.0 / np.log(A)
    print(f"Timescale of h alone: {tau_h:.2f} steps")

    print("\n1. Learning rate sweep (gradient descent, c = 1)")
    print("   eta    slow, Lyapunov   slow, outputs   slow / fast")
    for eta in (0.002, 0.01, 0.03, 0.1):
        lyap = lyapunov_exponents(eta)
        tau_slow, tau_out = slow_timescales(eta)
        print(
            f"   {eta:<6}  {tau_slow:>13.1f}   {tau_out:>13.1f}"
            f"   {tau_slow / (-1.0 / lyap[1]):>10.1f}"
        )

    eta = 0.01
    lags = (0, 1, 2, 5, 10, 20, 50, 100, 200, 400)
    typical = response(eta, max(lags))
    print(f"\n2. Typical output change per unit input change (eta = {eta})")
    print("   " + "  ".join(f"k={k}: {typical[k]:.2g}" for k in lags))

    print(f"\n3. Same function, different parameters (eta = {eta})")
    print("   rule              c   slow, Lyapunov   slow, outputs")
    for natural in (False, True):
        for c in (1.0, 2.0):
            tau_slow, tau_out = slow_timescales(eta, c, natural)
            rule = "natural gradient" if natural else "gradient descent"
            print(f"   {rule:<16}  {c:.0f}  {tau_slow:>14.1f}   {tau_out:>13.1f}")

    print(f"\n4. Adding a state variable that no output uses (eta = {eta})")
    without = lyapunov_exponents(eta)
    with_unused = lyapunov_exponents(eta, unused=True)
    print("   timescales without it: " + ", ".join(f"{-1 / e:.1f}" for e in without))
    print("   timescales with it:    " + ", ".join(f"{-1 / e:.1f}" for e in with_unused))
    same = np.array_equal(response(eta, 200), response(eta, 200, unused=True))
    print(f"   output responses identical: {same}")


if __name__ == "__main__":
    main()
