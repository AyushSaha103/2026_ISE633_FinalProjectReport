# Benchmark Datasets

This folder contains the raw benchmark measurements and interactive visualizations from Experiment (a) ($1 \times 1$ to $1000 \times 1000$ grid, plus zero-row boundary cases).

## Files

- **`experiment_a_measurements.csv`** — Tabular dataset (270 rows: 3 solvers $\times$ 90 grid points, covering 81 positive $(n,m)$ shapes plus $n=0$ boundary checks) extracted from the interactive benchmark logs. Columns include:
  - `method`, `n`, `m`, `status`
  - `runtime_ms`, `runtime_min_ms`, `runtime_max_ms` (median, min, and max across 3 timing repeats)
  - `memory_mib`, `peak_traced_bytes`, `sampled_rss_delta_bytes`
  - `iterations`, `objective`, `reference_objective`, `objective_excess_scaled`, `objective_relative_excess`, `stationarity_scaled`, `norm_error`
- **`experiment_a_theory_fit_summary.json`** — Benchmark configuration, hardware/software environment metadata, and full + held-out $R^2$/RMSE model-fit metrics for theoretical complexity regressions.
- **`experiment_a_runtime_interactive.html`** — Interactive Plotly 3D surface viewer for Experiment (a) runtime measurements and fitted theoretical surfaces (open locally in any web browser).
- **`experiment_a_memory_interactive.html`** — Interactive Plotly 3D surface viewer for Experiment (a) peak additional traced memory and fitted theoretical surfaces.
