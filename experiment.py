"""Run the five-qubit reweighting experiments with NumPy and Matplotlib."""

from itertools import combinations
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np


def local_grams():
    """Generate one pool of 64 states and a Gram matrix for each qubit pair."""
    rng = np.random.default_rng(9602)
    states = rng.normal(size=(64, 32)) + 1j * rng.normal(size=(64, 32))
    states /= np.linalg.norm(states, axis=1, keepdims=True)
    tensor = states.reshape((64,) + (2,) * 5)
    matrices = []
    for pair in combinations(range(5), 2):
        axes = np.array(pair) + 1
        block = np.moveaxis(tensor, axes, (1, 2)).reshape(64, 4, 8)
        centered = block @ block.conj().transpose(0, 2, 1) - np.eye(4) / 4
        flat = centered.reshape(64, -1)
        features = np.column_stack((flat.real, flat.imag))
        matrices.append(features @ features.T)
    return np.array(matrices)


def project_simplex(v):
    """Find the threshold for the Euclidean projection onto the simplex."""
    ordered = np.sort(v)[::-1]
    thresholds = (ordered.cumsum() - 1) / np.arange(1, v.size + 1)
    theta = thresholds[ordered > thresholds][-1]
    return np.maximum(v - theta, 0.0)


def solve(grams, q, gamma, power=0.5, c=0.8, steps=3000):
    """Evaluate p^(1), ..., p^(steps) and track the best feasible vector."""
    p = q.copy()
    best_value = np.inf
    history = np.empty(steps)
    counts = np.zeros(len(grams))
    for r in range(1, steps + 1):
        products = grams @ p
        errors = products @ p
        active = np.argmax(errors)
        if r > steps // 2:
            counts[active] += 1
        offset = p - q
        value = errors[active] + gamma / 2 * (offset @ offset)
        if value < best_value:
            best_value = value
            best_p = p.copy()
        history[r - 1] = best_value
        gradient = 2 * products[active] + gamma * offset
        p = project_simplex(p - (c / r**power) * gradient)
    return best_p, history, counts / counts.sum()


def lower_bound(grams, q, gamma, p, weights):
    """Minimize a lower model of the weighted errors plus the exact penalty."""
    product = weights @ (grams @ p)
    slope = 2 * product
    # Linearize only the quadratic errors. The penalty stays quadratic.
    if gamma == 0:
        return slope.min() - p @ product
    z = project_simplex(q - slope / gamma)
    offset = z - q
    return slope @ z - p @ product + gamma / 2 * (offset @ offset)


def plot_history(histories, bound, path):
    fig, ax = plt.subplots(figsize=(4.4, 2.65))
    for power, label in [(0, r"$0.8$"), (0.5, r"$0.8/\sqrt{r}$"), (1, r"$0.8/r$")]:
        values = histories[power]
        ax.loglog(np.arange(1, len(values) + 1), values - bound, label=label, lw=1.6)
    ax.grid(alpha=0.22)
    ax.legend(fontsize=9, loc="lower left")
    ax.set(xlabel="Iteration $r$", ylabel="Objective gap bound")
    fig.tight_layout()
    fig.savefig(path, metadata={"CreationDate": None})
    plt.close(fig)


def main():
    output = Path(__file__).resolve().parent
    pool = local_grams()
    lines = [
        "seed=9602, steps=3000, c=0.8, alpha_r=c/r^power",
        "M gamma power uniform best_F worst_error distance own_L shared_L best_F_minus_shared_L ms",
    ]
    for m in (16, 32, 64):
        grams = pool[:, :m, :m].copy()
        q = np.full(m, 1 / m)
        uniform = ((grams @ q) @ q).max()
        for gamma in ([0, 0.1, 1, 10] if m == 32 else [0.1]):
            compare_steps = m == 32 and gamma == 0.1
            powers = [0, 0.5, 1] if compare_steps else [0.5]
            histories = {}
            bounds = {}
            rows = []
            for power in powers:
                start = perf_counter()
                p, history, weights = solve(grams, q, gamma, power)
                elapsed_ms = 1000 * (perf_counter() - start)
                worst = ((grams @ p) @ p).max()
                distance = np.linalg.norm(p - q)
                histories[power] = history
                bounds[power] = lower_bound(grams, q, gamma, p, weights)
                rows.append((power, history[-1], worst, distance, elapsed_ms))

            # A lower bound for one run applies to every run of the same problem.
            shared_bound = max(bounds.values())
            for power, best, worst, distance, elapsed_ms in rows:
                gap = best - shared_bound
                if gap < -1e-12:
                    raise ArithmeticError("Lower bound exceeds a feasible objective")
                lines.append(
                    f"{m} {gamma} {power} {uniform:.12g} {best:.12g} {worst:.12g} "
                    f"{distance:.12g} {bounds[power]:.12g} {shared_bound:.12g} "
                    f"{max(0.0, gap):.8g} {elapsed_ms:.2f}"
                )
            if compare_steps:
                plot_history(histories, shared_bound, output / "gap.pdf")
    report = "\n".join(lines) + "\n"
    (output / "results.txt").write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
