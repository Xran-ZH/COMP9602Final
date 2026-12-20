# Convex Reweighting of Quantum State Ensembles for Worst-Case Local Moment Matching

**COMP9602 Optimization · Computational experiments**

A device can prepare one of several fixed five-qubit states. Which sampling probabilities make all ten two-qubit marginals as close as possible to the maximally mixed state?

We minimize the largest squared Frobenius error across the ten pairs, using one probability vector for all of them. The two solvers in [experiment.py](experiment.py) implement projected subgradient descent (PSG) and a primal-dual interior-point method (IPM) with damped Newton steps. NumPy handles the linear algebra and Matplotlib draws the figures.

## Main results

| Candidate states | Uniform error | PSG error | IPM error | PSG updates to target | IPM updates to target |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 0.007164 | 0.005231 | 0.005228 | 456 | 10 |
| 32 | 0.005328 | 0.002487 | 0.002483 | 785 | 10 |
| 64 | 0.002668 | 0.000760 | 0.000756 | 1,083 | 11 |

The error columns give the worst pair error at the start and at the end of each full run. The last two columns count updates until the best objective first came within $10^{-5}$ of the strongest lower bound for that pool. We compute these counts after the runs, starting at zero for uniform sampling.

For 32 states, minimizing the worst error instead of the mean lowered the worst error by **39.5%** and raised the mean error by **10.3%**. [Compare the ten pairs](data/pair_errors.csv).

## Reproduce the experiments

Run these commands from the repository root in a Python environment. The reference run used Python 3.14.0, NumPy 2.3.4 and Matplotlib 3.10.7.

```sh
python -m pip install -r requirements.txt
python experiment.py
```

One run regenerates the inputs, both figures, the solver summary and all four CSV files under `reproduced/`. This keeps the original timings intact. No external optimization solver or data download is required.

## Guide to the results

| Report | File | Contents |
| --- | --- | --- |
| Section VIII-A | [states.txt](states.txt) | 64 simulated states, each with 32 complex amplitudes in binary basis order |
| Figure 1 | [gap.pdf](gap.pdf) | Three PSG schedules and Newton on the same 32 states |
| Figure 2 | [scaling.pdf](scaling.pdf) | Convergence across all three pool sizes |
| Table I and Section VIII-B | [results.txt](results.txt) | Eight solver runs, objective bounds and timings |
| Sections VIII-C and VIII-D | [comparison.csv](data/comparison.csv) | Updates to a common accuracy and comparison of the two objectives |
| Section VIII-D | [probabilities.csv](data/probabilities.csv) | Sampling probability of every state under each objective |
| Section VIII-D | [pair_errors.csv](data/pair_errors.csv) | Squared error for each pair under each objective |
| Section VIII-E | [known_optimum.csv](data/known_optimum.csv) | Both solvers checked against the exact optimum $1/44$ |

### Reading the data

- **Inputs.** NumPy's `default_rng(9602)` generates the real and imaginary parts of one pool. Each row is normalized. The three instances use the first 16, 32 and 64 states of that pool. State and qubit indices start at 1. Qubit 1 is the leftmost bit.
- **Methods.** `PSG-a` uses a step of $0.8/r^a$ for 3,000 updates and returns the best evaluated point. The main comparison uses $a=0.5$. IPM stops at a KKT tolerance of $10^{-10}$. Both start from uniform sampling.
- **Bounds.** In `results.txt`, `own_L` is the lower bound from one run and `shared_L` is the largest such bound for the same pool. `F_minus_shared_L` bounds the remaining objective error. Figure 1 labels the initial point as iterate 1. Figure 2 labels it as update 0.
- **Baselines.** `uniform` assigns probability $1/M$ to each candidate. `mean_opt` and `minimax` use IPM to minimize the mean and the maximum pair error, respectively. The reduction in `comparison.csv` is relative to the mean-optimal solution. The reduction in `results.txt` is relative to uniform sampling.
- **Timing.** `ms` is the median of seven full solves of the same instance, excluding state generation, Gram matrix construction and plotting. The reference run used one BLAS thread. Times vary by machine and thread configuration.
