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
notebooks/study/variante_b.ipynb  adds Variante B (EBM) to the same instances: results, decision-relevant error, runtimes, shape functions, rank agreement
notebooks/study/variante_c.ipynb  adds Variante C (MLP, MSE and SPO+) for the PyEPO generator and runs all models on the own generator (planted): results, decision-relevant error, runtimes and compute, SHAP dependence, SHAP vs. PFI against the true relevance, rank agreement
notebooks/prestudy/
  shortest_path_no_planted_effects.ipynb
  shortest_path_including_planted_effects.ipynb
  knapsack_no_planted_effects.ipynb
  knapsack_including_planted_effects.ipynb
  prestudy_summary.ipynb        overview table of all four (reads the CSVs only)
results/prestudy/               CSV outputs of the notebooks (same names)
docs/prestudy/                  analysis notes
```

## Main study (Variante A, B and C)

`src/study.py` runs the same chain over many instances: instance size × seed × deg. Each seed fixes one instance (matrix B, for the knapsack also the weights) with its own training and test data. Per instance it trains every model in `Config.models` (Variante A: linear regression with MSE and with SPO+; Variante B: Explainable Boosting Machine with MSE; Variante C: MLP with MSE and with SPO+), solves the test instances with the predictions, and stores regret/MSE, the coefficient-based importance, PFI (ΔMSE, ΔMSE_adj, ΔRegret) and runtimes (labels, training, SHAP, test solve, PFI) plus CPU time and peak memory per job. The true cost function E[c|x] runs along as reference (`model = truth`).

Default grid: shortest path 5×5 and 10×10, knapsack 16 and 32 items; seeds 0–9; deg 1, 2, 4, 6; noise 0.5; n_train = n_test = 1000; K = 10 permutations.

```bash
uv run python src/study.py --problem shortest_path --quick   # smoke test, seconds
uv run python src/study.py --problem shortest_path
uv run python src/study.py --problem knapsack
uv run python src/study.py --problem knapsack --models ebm:mse   # add Variante B to existing results
# everything: both generators, both problems, all models (existing ones are skipped); caffeinate keeps the Mac awake
caffeinate -i uv run python src/study.py --problem shortest_path knapsack --design pyepo planted --models linear:mse linear:spo+ ebm:mse mlp:mse mlp:spo+
```

`--design planted` uses the own generator from the prestudy (critical, distracting and noise features); results go to `results/study/planted/…`, separate from `results/study/pyepo/…`.

**Progress and checkpoints:** every finished job is saved at once to `_jobs.nosync/` in the size folder (`.nosync` keeps iCloud from syncing it). After an abort (Ctrl+C, crash, sleep) start the same command again: saved jobs are taken over and only the rest is computed; the results are identical to an uninterrupted run. The folder is deleted once the size is written. Each job adds a line with progress, estimated finish time, system load, regret, CPU time and memory to `results/study/run.log` (`tail -f results/study/run.log`). `meta.json` gets a `compute` block per run (CPU time total and per model, peak memory per process, utilisation).

Output per size: `results/study/<design>/<problem>/size<k>/{models,features,coef,terms,instances}.csv` plus `meta.json` (config, n_jobs, wall time, hardware, package versions). Per size only the models missing from `models.csv` are computed and appended (the data parameters must match, otherwise the run stops), so an aborted run resumes and further variants can be added later; `meta.json` gets one entry per addition under `additional_runs`. `--overwrite` recomputes the whole size. `study.load(problem, table)` concatenates all sizes, `study.instance_table(problem)` gives one row per instance as a starting point for the aggregation. Runtimes depend slightly on `--n-jobs`.

The notebook `notebooks/study/variante_a.ipynb` does the same interactively (set `QUICK = True` for a smoke test).

**Variante B (EBM):** one additive `ExplainableBoostingRegressor` (package `interpret-core`) per output, without pairwise interactions (`interactions=0`), otherwise interpret defaults; MSE only. Inherent importance = mean absolute shape function on the training data, averaged over outputs; per-output values go to `terms.csv`. `study.term_check` checks them against the true structure B, `study.plot_ebm_shapes` plots shape functions of one instance.

**Caching:** rerunning a notebook recomputes nothing: `run` skips models already in `models.csv`, and all analysis functions read the stored CSVs. `run` also stores the test predictions of every model in `predictions_<model>.npz` per size (float32, git-ignored because of their size). New metrics on predictions therefore need no retraining. For results computed before this cache existed, `study.cache_predictions(problem)` retrains each model once without PFI (same data and seed) and checks that the recomputed regret matches `models.csv` exactly.

**Decision-relevant error:** `study.prediction_quality(problem)` splits each model's error against E[c|x] into a decision-neutral part (positive scaling; for the shortest path also node-potential shifts, i.e. the range of the transposed incidence matrix) and the decision-relevant rest; `plot_relative` shows MSE, relevant error and regret relative to the linear MSE model.

**Variante C (MLP):** two hidden layers with 64 units each, ReLU; trained like Variante A with MSE and with SPO+, but with learning rate 0.001 (Adam default) instead of 0.01, because with 0.01 the MLP overfits under SPO+. Importance = exact interventional SHAP values over all 2^5 feature subsets (`study.shap_values`, checked against `shap.KernelExplainer`, max. deviation < 1e-6) on the test observations, background = 100 random training observations; mean absolute SHAP value per output in `terms.csv`, averaged over outputs in `features.csv` (`inherent`), as for the EBM.

Further models: add a `fit_<family>` returning `Fitted` and register it in `FAMILIES`.

## Setup

Requires [uv](https://docs.astral.sh/uv/) and a Gurobi license (the pip `gurobipy` ships a size-limited license, which is enough for these problem sizes).

```bash
uv sync
uv run jupyter lab
```

The notebooks load the CSVs from `results/prestudy/` if present; delete a CSV to rerun the experiment. `prestudy.run(..., n_jobs=...)` runs the models in parallel processes (default: all cores but two); results do not depend on `n_jobs`. Rough runtimes with 12 processes: shortest path a few minutes per notebook, knapsack 15–20 min per notebook.

## License

MIT, see [LICENSE](LICENSE).
