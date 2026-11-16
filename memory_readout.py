"""Decode past bits from frozen RNN states before and after parity training.

Compare affine least squares with RBF kernel ridge regression, using raw and
whitened states. Select kernel settings on validation data, then evaluate once
on separate test data. All transformations are fitted on training states only.
Also measure how far the last state moves when each of these bits is flipped.
Only NumPy is required; the kernel fits have quadratic memory cost in --train.
Takes about 2 minutes with the defaults, which use 3 processes.
"""

import argparse
import json
import os
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402

from learning_in_time import memory_states  # noqa: E402
from memory_drift import CHECKS, LAGS, N, train  # noqa: E402

SCALES = (0.25, 0.5, 1.0, 2.0)
ALPHAS = (1e-7, 1e-5, 1e-3, 0.1, 1.0, 10.0)
WHITEN_FLOOR = 1e-8


def copy_memory(memory, _rng):
    return tuple(value.copy() for value in memory)


def encode(bits, memory):
    return np.concatenate([
        memory_states(bits[start:start + 512], memory)[-1]
        for start in range(0, len(bits), 512)
    ])


def influence(bits, memory):
    """Median and smallest distance the last state moves when the bit at each lag is flipped."""
    last = encode(bits, memory)
    medians, smallest = [], []
    for lag in LAGS:
        flipped = bits.copy()
        flipped[:, N - 1 - lag] *= -1
        moved = np.linalg.norm(encode(flipped, memory) - last, axis=1)
        medians.append(float(np.median(moved)))
        smallest.append(float(moved.min()))
    return {"median": medians, "smallest": smallest}


def transform_states(states, whiten=False):
    fit, *others = states
    center = fit.mean(axis=0)
    centered = fit - center
    if whiten:
        values, vectors = np.linalg.eigh(centered.T @ centered / len(fit))
        floor = max(values[-1] * WHITEN_FLOOR, np.finfo(float).tiny)
        matrix = vectors / np.sqrt(np.maximum(values, floor))
    else:
        matrix = np.diag(1.0 / np.maximum(fit.std(axis=0), 1e-12))
    return [centered @ matrix, *[(value - center) @ matrix for value in others]]


def linear_readout(states, labels):
    fit, _, test = states
    design = np.column_stack((fit, np.ones(len(fit))))
    weights = np.linalg.lstsq(design, labels[0], rcond=None)[0]
    return np.column_stack((test, np.ones(len(test)))) @ weights


def squared_distances(left, right):
    distances = (
        np.sum(left * left, axis=1)[:, None]
        + np.sum(right * right, axis=1)[None, :]
        - 2.0 * left @ right.T
    )
    return np.maximum(distances, 0.0)


def kernel_readout(states, labels):
    fit, validation, test = states
    y_fit, y_validation, _ = labels
    y_mean = y_fit.mean(axis=0)
    centered_y = y_fit - y_mean
    distances = squared_distances(fit, fit)
    typical = np.median(distances[np.triu_indices(len(fit), 1)])
    typical = max(float(typical), np.finfo(float).eps)
    validation_distances = squared_distances(validation, fit)
    best_error = np.full(y_fit.shape[1], np.inf)
    best_weights = np.zeros((len(fit), y_fit.shape[1]))
    best_scale = np.zeros(y_fit.shape[1])
    best_alpha = np.zeros(y_fit.shape[1])
    centers = {}
    for scale in SCALES:
        kernel = np.exp(-distances / (2 * typical * scale**2))
        mean = kernel.mean(axis=0)
        total = float(mean.mean())
        centers[scale] = mean, total
        kernel -= mean[:, None] + mean[None, :] - total
        values, vectors = np.linalg.eigh(kernel)
        values = np.maximum(values, 0.0)
        projected = vectors.T @ centered_y
        validation_kernel = np.exp(-validation_distances / (2 * typical * scale**2))
        validation_kernel -= mean + validation_kernel.mean(axis=1)[:, None] - total
        for alpha in ALPHAS:
            weights = vectors @ (projected / (values[:, None] + alpha))
            predictions = validation_kernel @ weights + y_mean
            errors = np.mean((predictions - y_validation)**2, axis=0)
            improved = errors < best_error
            best_error[improved] = errors[improved]
            best_weights[:, improved] = weights[:, improved]
            best_scale[improved] = scale
            best_alpha[improved] = alpha
    # Test labels never select preprocessing, bandwidth, regularization, or weights.
    test_distances = squared_distances(test, fit)
    predictions = np.empty_like(labels[2])
    for scale in np.unique(best_scale):
        mean, total = centers[scale]
        kernel = np.exp(-test_distances / (2 * typical * scale**2))
        kernel -= mean + kernel.mean(axis=1)[:, None] - total
        columns = best_scale == scale
        predictions[:, columns] = kernel @ best_weights[:, columns] + y_mean[columns]
    settings = [
        {"scale": float(scale), "alpha": float(alpha), "validation_mse": float(error)}
        for scale, alpha, error in zip(best_scale, best_alpha, best_error)
    ]
    return predictions, settings


def scores(predictions, labels):
    return {
        # Uniform independent +/-1 inputs have population mean 0 and variance 1.
        "r2": (1.0 - np.mean((predictions - labels)**2, axis=0)).tolist(),
        "accuracy": np.mean((predictions >= 0) == (labels > 0), axis=0).tolist(),
    }


def compare(states, labels):
    standardized = transform_states(states)
    result = {"linear": scores(linear_readout(standardized, labels), labels[2])}
    for name, features in (("rbf", standardized), ("whitened_rbf", transform_states(states, True))):
        predictions, settings = kernel_readout(features, labels)
        result[name] = {**scores(predictions, labels[2]), "settings": settings}
    return result


def run_seed(job):
    seed, steps, counts = job
    print(f"Seed {seed}: training RNN for {steps} steps", flush=True)
    snapshots = train("parity", seed, True, steps, measure=copy_memory)
    rng = np.random.default_rng(100_000 + seed)
    bits = [rng.choice((-1.0, 1.0), (count, N)) for count in counts]
    labels = [value[:, [N - 1 - lag for lag in LAGS]] for value in bits]
    results = {}
    for checkpoint in (0, steps):
        print(f"Seed {seed}: fitting readouts at step {checkpoint}", flush=True)
        states = [encode(value, snapshots[checkpoint]) for value in bits]
        results[str(checkpoint)] = {**compare(states, labels), "influence": influence(bits[2], snapshots[checkpoint])}
    return {"seed": seed, "checkpoints": results}


def control():
    # Z=(UV,V) preserves U, but U is orthogonal to all affine functions of Z.
    pairs = np.array([[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]])
    states = np.column_stack((pairs[:, 0] * pairs[:, 1], pairs[:, 1]))
    labels = pairs[:, :1]
    result = compare([states] * 3, [labels] * 3)
    assert abs(result["linear"]["r2"][0]) < 1e-10
    assert result["rbf"]["r2"][0] > 0.999
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, choices=CHECKS[1:], default=10_000)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--train", type=int, default=2000)
    parser.add_argument("--validation", type=int, default=2000)
    parser.add_argument("--test", type=int, default=8000)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if min(args.seeds, args.workers, args.train, args.validation, args.test) < 1 or args.train < 2:
        parser.error("counts must be positive and --train must be at least 2")
    counts = (args.train, args.validation, args.test)
    result = {
        "settings": {
            "steps": args.steps, "seeds": args.seeds, "counts": dict(zip(("train", "validation", "test"), counts)),
            "sequence_length": N, "lags": list(LAGS), "scales": list(SCALES), "alphas": list(ALPHAS),
            "whitening_eigenvalue_floor": WHITEN_FLOOR,
            "numpy_version": np.__version__,
        },
        "control": control(), "runs": [],
    }
    print(f"Parity-trained RNN; lags {LAGS}; train / validation / test {counts}", flush=True)
    print("Control: affine R2=0, RBF R2>0.999 for the invertible encoding (UV,V)", flush=True)
    jobs = [(seed, args.steps, counts) for seed in range(args.seeds)]
    with Pool(min(args.workers, args.seeds)) as pool:
        for run in pool.imap_unordered(run_seed, jobs):
            result["runs"].append(run)
            print(f"Completed seed {run['seed']}", flush=True)
    result["runs"].sort(key=lambda run: run["seed"])
    for checkpoint in (0, args.steps):
        print(f"\nRNN training step {checkpoint}: test R2 / accuracy, mean over {args.seeds} seeds")
        for name in ("linear", "rbf", "whitened_rbf"):
            rows = [run["checkpoints"][str(checkpoint)][name] for run in result["runs"]]
            r2 = np.mean([row["r2"] for row in rows], axis=0)
            accuracy = np.mean([row["accuracy"] for row in rows], axis=0)
            print(f"  {name:<14}" + "  ".join(f"{r:.3f} / {a:.3f}" for r, a in zip(r2, accuracy)))
        moved = [run["checkpoints"][str(checkpoint)]["influence"] for run in result["runs"]]
        median = np.mean([row["median"] for row in moved], axis=0)
        smallest = np.min([row["smallest"] for row in moved], axis=0)
        print("  distance the state moves when the bit is flipped, median (smallest over all runs):")
        print("                " + "  ".join(f"{m:.1e} ({s:.1e})" for m, s in zip(median, smallest)))
    if args.output:
        args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
