"""Run the five-qubit reweighting experiments with NumPy and Matplotlib."""

from functools import partial
from itertools import combinations
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np


def candidate_states():
    """Row i holds the amplitudes of state i in binary computational order."""
    rng = np.random.default_rng(9602)
    states = rng.normal(size=(64, 32)) + 1j * rng.normal(size=(64, 32))
    return states / np.linalg.norm(states, axis=1, keepdims=True)


def save_states(states, path):
    with path.open("w", encoding="utf-8") as stream:
        print("state basis real imaginary", file=stream)
        for i, state in enumerate(states, start=1):
            for b, amplitude in enumerate(state):
                print(i, f"{b:05b}", amplitude.real, amplitude.imag, file=stream)


def local_grams(states=None):
    """Trace out the other three qubits and build one Gram matrix per pair."""
    if states is None:
        states = candidate_states()
    count = len(states)
    tensor = states.reshape((count,) + (2,) * 5)
    matrices = []
    for pair in combinations(range(5), 2):
        axes = np.array(pair) + 1
        block = np.moveaxis(tensor, axes, (1, 2)).reshape(count, 4, 8)
        centered = block @ block.conj().transpose(0, 2, 1) - np.eye(4) / 4
        flat = centered.reshape(count, -1)
        features = np.column_stack((flat.real, flat.imag))
        matrices.append(features @ features.T)
    return np.array(matrices)


def project_simplex(v):
    """Find the threshold for the Euclidean projection onto the simplex."""
    ordered = np.sort(v)[::-1]
    thresholds = (ordered.cumsum() - 1) / np.arange(1, v.size + 1)
    theta = thresholds[ordered > thresholds][-1]
    return np.maximum(v - theta, 0.0)


def solve(grams, power=0.5, c=0.8, steps=3000):
    """Evaluate p^(1), ..., p^(steps) and track the best feasible vector."""
    m = grams.shape[-1]
    p = np.full(m, 1 / m)
    best_value = np.inf
    history = np.empty(steps)
    counts = np.zeros(len(grams))
    for r in range(1, steps + 1):
        products = grams @ p
        errors = products @ p
        active = np.argmax(errors)
        if r > steps // 2:
            counts[active] += 1
        value = errors[active]
        if value < best_value:
            best_value = value
            best_p = p.copy()
        history[r - 1] = best_value
        subgradient = 2 * products[active]
        p = project_simplex(p - (c / r**power) * subgradient)
    return best_p, history, counts / counts.sum()


def lower_bound(grams, p, weights):
    """Minimize the tangent of the weighted quadratic over the simplex."""
    product = weights @ (grams @ p)
    return 2 * product.min() - p @ product


def interior_point(grams, tol=1e-10, max_steps=100):
    """Damped Newton steps for the epigraph problem's perturbed KKT system."""
    pairs, m, _ = grams.shape
    # x = (p, t), y = (lambda, mu), a @ x = 1.
    a = np.r_[np.ones(m), 0.0]
    uniform = np.full(m, 1 / m)
    initial = ((grams @ uniform) @ uniform).max()
    margin = max(initial, 1e-3)
    x = np.r_[uniform, initial + margin]
    y = np.r_[np.full(pairs, 1 / pairs), np.full(m, margin)]
    nu = 0.0
    history = []

    def evaluate(x, y, nu):
        p = x[:-1]
        products = grams @ p
        errors = products @ p
        slack = np.r_[x[-1] - errors, p]
        # J differentiates the inequalities f(x) <= 0, so slack = -f(x).
        jac = np.zeros((pairs + m, m + 1))
        jac[:pairs, :-1] = 2 * products
        jac[:pairs, -1] = -1
        jac[pairs:, :-1] = -np.eye(m)
        dual = jac.T @ y + nu * a
        dual[-1] += 1
        residual = np.r_[dual, a @ x - 1, slack * y]
        return errors.max(), slack, jac, residual

    value, slack, jac, residual = evaluate(x, y, nu)
    for step in range(max_steps + 1):
        history.append(value)
        gap = slack @ y
        if gap <= tol and np.linalg.norm(residual[:m + 2], np.inf) <= tol:
            p = x[:-1] / x[:-1].sum()
            weights = y[:pairs] / y[:pairs].sum()
            return p, np.minimum.accumulate(history), weights
        if step == max_steps:
            break

        target = 0.1 * gap / len(y)
        rhs = residual.copy()
        rhs[m + 2:] -= target
        # Unknowns are ordered as (dx, dnu, dy).
        system = np.zeros((len(rhs), len(rhs)))
        system[:m, :m] = 2 * np.einsum("a,aij->ij", y[:pairs], grams)
        system[:m + 1, m + 1] = a
        system[m + 1, :m + 1] = a
        system[:m + 1, m + 2:] = jac.T
        system[m + 2:, :m + 1] = -y[:, None] * jac
        system[m + 2:, m + 2:] = np.diag(slack)
        direction = np.linalg.solve(system, -rhs)
        dx, dnu, dy = direction[:m + 1], direction[m + 1], direction[m + 2:]

        length = 1.0
        while length >= 1e-14:
            trial_x = x + length * dx
            trial_y = y + length * dy
            trial_nu = nu + length * dnu
            if np.all(trial_y > 0):
                trial = evaluate(trial_x, trial_y, trial_nu)
                trial_residual = trial[-1].copy()
                trial_residual[m + 2:] -= target
                limit = (1 - 0.01 * length) * np.linalg.norm(rhs)
                if np.all(trial[1] > 0) and np.linalg.norm(trial_residual) <= limit:
                    x, y, nu = trial_x, trial_y, trial_nu
                    value, slack, jac, residual = trial
                    break
            length *= 0.5
        else:
            raise RuntimeError("Newton line search failed")
    raise RuntimeError("Interior-point iteration limit reached")


def plot_history(histories, bound, path):
    fig, ax = plt.subplots(figsize=(4.6, 2.9))
    labels = {
        "PSG-0": r"PSG, $0.8$",
        "PSG-0.5": r"PSG, $0.8/\sqrt{r}$",
        "PSG-1": r"PSG, $0.8/r$",
        "IPM": "Primal-dual Newton",
    }
    for method, values in histories.items():
        index = np.arange(1, len(values) + 1)
        marker = "o" if method == "IPM" else None
        ax.loglog(index, values - bound, label=labels[method], lw=1.6,
                  marker=marker, markersize=3)
    ax.grid(alpha=0.22)
    ax.legend(fontsize=8.5, loc="lower right")
    ax.set(xlabel="Iterate index (1 = uniform)", ylabel="Objective gap bound")
    fig.tight_layout()
    fig.savefig(path, metadata={"CreationDate": None})
    plt.close(fig)


def main():
    output = Path(__file__).resolve().parent
    states = candidate_states()
    save_states(states, output / "states.txt")
    pool = local_grams(states)
    lines = [
        "seed=9602, PSG-power uses 0.8/r^power, IPM tolerance=1e-10, median of 7 runs",
        "M method updates uniform_F F reduction_pct own_L shared_L F_minus_shared_L ms",
    ]
    for m in (16, 32, 64):
        grams = pool[:, :m, :m].copy()
        powers = (0, 0.5, 1) if m == 32 else (0.5,)
        methods = {f"PSG-{power}": partial(solve, power=power) for power in powers}
        methods["IPM"] = interior_point
        histories = {}
        bounds = {}
        times = {}
        objectives = {}
        for method, run in methods.items():
            timings = []
            for _ in range(7):
                start = perf_counter()
                p, history, weights = run(grams)
                timings.append(1000 * (perf_counter() - start))
            times[method] = np.median(timings)
            histories[method] = history
            bounds[method] = lower_bound(grams, p, weights)
            objectives[method] = ((grams @ p) @ p).max()

        # A lower bound applies to all runs on the same fixed set of states.
        shared_bound = max(bounds.values())
        for method, history in histories.items():
            updates = len(history) - 1 if method == "IPM" else len(history)
            uniform, value = history[0], objectives[method]
            reduction = 100 * (uniform - value) / uniform
            gap = value - shared_bound
            if gap < -1e-12:
                raise ArithmeticError("Lower bound exceeds a feasible objective")
            lines.append(
                f"{m} {method} {updates} {uniform:.14g} {value:.14g} {reduction:.6f} "
                f"{bounds[method]:.14g} {shared_bound:.14g} "
                f"{max(0.0, gap):.8g} {times[method]:.2f}"
            )
        if m == 32:
            plot_history(histories, shared_bound, output / "gap.pdf")
    report = "\n".join(lines) + "\n"
    (output / "results.txt").write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
