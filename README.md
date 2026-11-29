# FeatureSelection-XAI-SPOPlus-MSE

Seminar paper code (TU Dresden, WS 2026/27): How does the training loss, prediction loss (MSE) vs. decision loss (SPO+), change which features an XAI method reports as important in predict-then-optimize?

The pre-study trains a linear model with MSE and with SPO+ and compares permutation feature importance (ΔMSE, ΔMSE_adj, Δ normalized regret) on two problems:

- **Shortest path** on a k×k grid (LP, minimization)
- **Knapsack**, 2-dimensional 0-1, 32 items, fixed weights, uncertain item values (binary IP, maximization)

Each problem is run with the PyEPO standard generator and with an own generator with planted effects (critical, distractor and noise features).

## Structure

```
src/prestudy.py                 generators, training, PFI, plot/analysis helpers (problem as parameter)
src/study.py                    main study pipeline over instances (sizes × seeds × deg), CLI
notebooks/study/variante_a.ipynb  runs the main study (Variante A) and shows results, runtimes, rank agreement, coefficients
notebooks/prestudy/
  shortest_path_no_planted_effects.ipynb
  shortest_path_including_planted_effects.ipynb
  knapsack_no_planted_effects.ipynb
  knapsack_including_planted_effects.ipynb
  prestudy_summary.ipynb        overview table of all four (reads the CSVs only)
results/prestudy/               CSV outputs of the notebooks (same names)
docs/prestudy/                  analysis notes
```

## Main study (Variante A)

`src/study.py` runs the same chain over many instances: instance size × seed × deg. Each seed fixes one instance (matrix B, for the knapsack also the weights) with its own training and test data. Per instance it trains every model in `Config.models` (now: linear regression with MSE and with SPO+), solves the test instances with the predictions, and stores regret/MSE, the coefficient-based importance, PFI (ΔMSE, ΔMSE_adj, ΔRegret) and runtimes (labels, training, test solve, PFI). The true cost function E[c|x] runs along as reference (`model = truth`).

Default grid: shortest path 5×5 and 10×10, knapsack 16 and 32 items; seeds 0–9; deg 1, 2, 4, 6; noise 0.5; n_train = n_test = 1000; K = 10 permutations.

```bash
uv run python src/study.py --problem shortest_path --quick   # smoke test, seconds
uv run python src/study.py --problem shortest_path
uv run python src/study.py --problem knapsack
```

Output per size: `results/study/pyepo/<problem>/size<k>/{models,features,coef,instances}.csv` plus `meta.json` (config, n_jobs, wall time, hardware, package versions). Existing sizes are skipped, so an aborted run resumes; `--overwrite` recomputes. `study.load(problem, table)` concatenates all sizes, `study.instance_table(problem)` gives one row per instance as a starting point for the aggregation. Runtimes depend slightly on `--n-jobs`.

The notebook `notebooks/study/variante_a.ipynb` does the same interactively (set `QUICK = True` for a smoke test).

Variants B and C: add a `fit_<family>` returning `Fitted` and register it in `FAMILIES`.

## Setup

Requires [uv](https://docs.astral.sh/uv/) and a Gurobi license (the pip `gurobipy` ships a size-limited license, which is enough for these problem sizes).

```bash
uv sync
uv run jupyter lab
```

The notebooks load the CSVs from `results/prestudy/` if present; delete a CSV to rerun the experiment. `prestudy.run(..., n_jobs=...)` runs the models in parallel processes (default: all cores but two); results do not depend on `n_jobs`. Rough runtimes with 12 processes: shortest path a few minutes per notebook, knapsack 15–20 min per notebook.

## License

MIT, see [LICENSE](LICENSE).
