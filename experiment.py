"""Run the five-qubit reweighting experiments with NumPy and Matplotlib."""

import csv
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


def write_csv(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header.split())
        writer.writerows(rows)


def check_small_instance(path):
    # Marginals of |a>|b> are diagonal, so four entries per pair suffice.
    pairs = np.array([[0, 0], [1, 0], [2, 1], [3, 2], [3, 3]])
    features = np.eye(4)[pairs.T] - 0.25
    grams = features @ features.transpose(0, 2, 1)
    p = np.array([2, 2, 3, 2, 2]) / 11
    np.testing.assert_allclose((grams @ p) @ p, 1 / 44)
    np.testing.assert_allclose(grams.mean(axis=0) @ p, np.ones(5) / 44)
    rows = []
    for method, run, tolerance in (("PSG-0.5", solve, 1e-3), ("IPM", interior_point, 1e-12)):
        x, _, _ = run(grams)
        value = ((grams @ x) @ x).max()
        error = abs(value - 1 / 44)
        if error > tolerance:
            raise ArithmeticError(f"{method} missed the known optimum by {error}")
        rows.append((method, 1 / 44, value, error))
    write_csv(path, "method exact_F F absolute_error", rows)


def plot_scaling(curves, path, tolerance):
    """Each curve starts at update zero, the uniform distribution."""
    fig, axes = plt.subplots(1, 2, figsize=(4.9, 2.7), sharey=True)
    styles = [(16, "#005f92", "-"), (32, "#c44c15", "--"), (64, "#007758", "-.")]
    for m, color, style in styles:
        for ax, gaps in zip(axes, curves[m]):
            ax.semilogy(np.arange(len(gaps)), gaps, color=color, ls=style,
                        lw=1.4, label=f"$M={m}$")
    axes[0].set_ylabel("Objective gap bound", fontsize=9)
    for ax, title, limit, ticks in zip(axes, ("PSG", "Primal-dual Newton"),
                                      (3000, 20), ([0, 1000, 2000, 3000], [0, 5, 10, 15, 20])):
        ax.set_xlim(0, limit)
        ax.set_xticks(ticks)
        ax.set_ylim(1e-11, 1e-2)
        ax.set_title(title, fontsize=9, pad=4)
        ax.axhline(tolerance, color="#555555", ls=":", lw=1)
        ax.tick_params(labelsize=8)
        ax.grid(axis="y", alpha=0.15)
        ax.set_xlabel("Updates", fontsize=9, labelpad=2)
    axes[0].set_yticks([1e-2, 1e-5, 1e-8, 1e-11])
    axes[0].legend(loc="lower right", fontsize=8, frameon=False)
    fig.tight_layout(pad=0.4, w_pad=0.6)
    fig.savefig(path,
                metadata={"CreationDate": None})
    plt.close(fig)


def compare_objectives(grams, p, pair_rows, probability_rows):
    """Solve the mean-error baseline on the same pool as the minimax IPM."""
    m = len(p)
    avg = grams.mean(axis=0, keepdims=True)
    q, _, dual = interior_point(avg)
    uniform = grams.mean(axis=(1, 2))
    mean_errors = (grams @ q) @ q
    max_errors = (grams @ p) @ p
    if abs(mean_errors.mean() - lower_bound(avg, q, dual)) > 1e-9:
        raise ArithmeticError("Mean-error solution failed its optimality check")
    for a, (i, j) in enumerate(combinations(range(1, 6), 2)):
        pair_rows.append((m, i, j, uniform[a], mean_errors[a], max_errors[a]))
    for i, (mean_p, minimax_p) in enumerate(zip(q, p), start=1):
        probability_rows.append((m, i, 1 / m, mean_p, minimax_p))
    return (mean_errors.mean(), mean_errors.max(), max_errors.mean(), max_errors.max(),
            100 * (1 - max_errors.max() / mean_errors.max()))


def main():
    # Keep the original measurements intact when reproducing the results.
    output = Path(__file__).resolve().parent / "reproduced"
    data = output / "data"
    data.mkdir(parents=True, exist_ok=True)
    check_small_instance(data / "known_optimum.csv")
    curves = {}
    comparisons, pair_rows, probability_rows = [], [], []
    tolerance = 1e-5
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
            if method == "IPM":
                minimax_p = p.copy()

        # A lower bound applies to all runs on the same fixed set of states.
        shared_bound = max(bounds.values())
        curves[m] = (histories["PSG-0.5"] - shared_bound, histories["IPM"] - shared_bound)
        # First crossing is retrospective, using the best bound across all runs.
        hits = []
        for gaps in curves[m]:
            indices = np.flatnonzero(gaps <= tolerance)
            hits.append(int(indices[0]) if indices.size else None)
        metrics = compare_objectives(grams, minimax_p, pair_rows, probability_rows)
        comparisons.append((m, tolerance, *hits, *metrics))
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
    plot_scaling(curves, output / "scaling.pdf", tolerance)
    write_csv(data / "comparison.csv",
              "M tolerance PSG_updates IPM_updates mean_opt_mean mean_opt_max "
              "minimax_mean minimax_max worst_reduction_pct", comparisons)
    write_csv(data / "pair_errors.csv",
              "M qubit_1 qubit_2 uniform mean_opt minimax", pair_rows)
    write_csv(data / "probabilities.csv",
              "M state uniform mean_opt minimax", probability_rows)
    report = "\n".join(lines) + "\n"
    (output / "results.txt").write_text(report, encoding="utf-8")
    print(report, end="")
    print(f"Saved both figures and all numerical results to {output}")


if __name__ == "__main__":
    main()
