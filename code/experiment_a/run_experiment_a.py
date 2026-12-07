"""Reproduce Experiment (a) benchmark measurements and theory fits (1x1 to 1000x1000)."""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import time
import tracemalloc
from pathlib import Path

# Enforce single-threaded BLAS before importing numpy/scipy to match benchmark conditions.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
import scipy
from scipy import optimize

from solvers import solve_kkt, solve_pgd, solve_svd

GRID_SIZES = [0, 1, 32, 100, 200, 350, 500, 700, 850, 1000]
SEED = 20261130
REPEATS = 3
PGD_ITERATIONS = 300


def sample_matrix(rng: np.random.Generator, n: int, m: int) -> np.ndarray:
    """Sample an n x m float64 matrix with alternating U(-180, 180) / U(-240, 240) columns."""
    A = np.empty((n, m), dtype=np.float64)
    if n > 0 and m > 0:
        even_cols = (m + 1) // 2
        odd_cols = m // 2
        A[:, 0::2] = rng.uniform(-180.0, 180.0, size=(n, even_cols))
        if odd_cols > 0:
            A[:, 1::2] = rng.uniform(-240.0, 240.0, size=(n, odd_cols))
    return A


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def design_matrix(method: str, metric: str, n_arr: np.ndarray, m_arr: np.ndarray) -> tuple[np.ndarray, list[str]]:
    k_arr = np.minimum(n_arr, m_arr)
    ones = np.ones_like(n_arr, dtype=np.float64)
    if metric == "runtime_ms":
        if method == "KKT + eigen":
            X = np.column_stack([ones, (n_arr * m_arr**2) / 1e9, (m_arr**3) / 1e9])
            terms = ["1", "nm^2 / 10^9", "m^3 / 10^9"]
        elif method == "SVD + nullspace recovery":
            X = np.column_stack([ones, (n_arr * m_arr * k_arr) / 1e9])
            terms = ["1", "nm*min(n,m) / 10^9"]
        else:
            X = np.column_stack([ones, (n_arr * m_arr**2) / 1e9, (PGD_ITERATIONS * m_arr**2) / 1e9])
            terms = ["1", "nm^2 / 10^9", "Tm^2 / 10^9"]
    else:
        if method == "SVD + nullspace recovery":
            X = np.column_stack([ones, ((n_arr + m_arr) * k_arr) / 1e6])
            terms = ["1", "(n+m)min(n,m) / 10^6"]
        else:
            X = np.column_stack([ones, (m_arr**2) / 1e6])
            terms = ["1", "m^2 / 10^6"]
    return X, terms


def fit_models(rows: list[dict], metric: str) -> dict:
    """Fit nonnegative theoretical complexity models and affine baseline planes (full & 20% held-out)."""
    pos_rows = [r for r in rows if r["n"] > 0 and r["m"] > 0]
    shapes = sorted({(r["n"], r["m"]) for r in pos_rows})
    split_rng = np.random.default_rng(42)
    perm = split_rng.permutation(len(shapes))
    n_test = max(1, int(round(0.2 * len(shapes))))
    test_shapes = {shapes[i] for i in perm[:n_test]}

    fits = {}
    for method in ["KKT + eigen", "SVD + nullspace recovery", "PGD via M"]:
        m_rows = [r for r in pos_rows if r["method"] == method]
        n_arr = np.array([r["n"] for r in m_rows], dtype=np.float64)
        m_arr = np.array([r["m"] for r in m_rows], dtype=np.float64)
        y = np.array([r[metric] for r in m_rows], dtype=np.float64)

        X_th, terms = design_matrix(method, metric, n_arr, m_arr)
        X_pl = np.column_stack([np.ones_like(n_arr), n_arr / 1000.0, m_arr / 1000.0])

        coef_th, _ = optimize.nnls(X_th, y)
        coef_pl, *_ = np.linalg.lstsq(X_pl, y, rcond=None)

        is_test = np.array([(r["n"], r["m"]) in test_shapes for r in m_rows])
        coef_th_tr, _ = optimize.nnls(X_th[~is_test], y[~is_test])
        coef_pl_tr, *_ = np.linalg.lstsq(X_pl[~is_test], y[~is_test], rcond=None)

        fits[method] = {
            "coefficients": coef_th.tolist(),
            "terms": terms,
            "plane_coefficients": coef_pl.tolist(),
            "theory": {"r2": r2_score(y, X_th @ coef_th), "rmse": rmse(y, X_th @ coef_th)},
            "plane": {"r2": r2_score(y, X_pl @ coef_pl), "rmse": rmse(y, X_pl @ coef_pl)},
            "held_out": {
                "theory": {
                    "r2": r2_score(y[is_test], X_th[is_test] @ coef_th_tr),
                    "rmse": rmse(y[is_test], X_th[is_test] @ coef_th_tr),
                },
                "plane": {
                    "r2": r2_score(y[is_test], X_pl[is_test] @ coef_pl_tr),
                    "rmse": rmse(y[is_test], X_pl[is_test] @ coef_pl_tr),
                },
            },
            "observations": int(len(y)),
            "units": "ms" if metric == "runtime_ms" else "MiB",
        }
    return fits


def run_benchmark(output_dir: Path, repeats: int, pgd_iterations: int) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    solvers = [
        ("KKT + eigen", lambda A, v0: solve_kkt(A, v0)),
        ("SVD + nullspace recovery", lambda A, v0: solve_svd(A, v0)),
        ("PGD via M", lambda A, v0: solve_pgd(A, v0, iterations=pgd_iterations)),
    ]

    t_start = time.perf_counter()
    all_rows: list[dict] = []

    for n in GRID_SIZES:
        for m in GRID_SIZES:
            if m == 0:
                continue
            A = sample_matrix(rng, n, m)
            v0 = rng.normal(size=m).astype(np.float64)
            v0 /= np.linalg.norm(v0)
            frob_sq = float(np.sum(A * A))

            # Compute SVD reference objective for accuracy comparison
            f_ref, _ = solve_svd(A, v0)
            ref_obj = float(np.sum((A @ f_ref) ** 2)) if n > 0 else 0.0

            for method_name, solver_fn in solvers:
                # 1. Measure peak traced auxiliary memory in an isolated call
                tracemalloc.start()
                f_sol, iters = solver_fn(A, v0)
                _, peak_bytes = tracemalloc.get_traced_memory()
                tracemalloc.stop()

                # 2. Measure runtime across timing repeats
                samples_ms = []
                for _ in range(repeats):
                    t0 = time.perf_counter_ns()
                    f_sol, iters = solver_fn(A, v0)
                    t1 = time.perf_counter_ns()
                    samples_ms.append((t1 - t0) / 1e6)

                obj = float(np.sum((A @ f_sol) ** 2)) if n > 0 else 0.0
                norm_err = float(abs(np.linalg.norm(f_sol) - 1.0))
                if n > 0 and frob_sq > 0:
                    M = A.T @ A
                    stat_scaled = float(np.linalg.norm(M @ f_sol - obj * f_sol) / frob_sq)
                    exc_scaled = float(max(0.0, obj - ref_obj) / frob_sq)
                else:
                    stat_scaled = 0.0
                    exc_scaled = 0.0
                rel_exc = float((obj - ref_obj) / ref_obj) if ref_obj > 0 else None

                all_rows.append(
                    {
                        "method": method_name,
                        "n": n,
                        "m": m,
                        "status": "ok",
                        "runtime_ms": float(np.median(samples_ms)),
                        "runtime_min_ms": float(np.min(samples_ms)),
                        "runtime_max_ms": float(np.max(samples_ms)),
                        "memory_mib": float(peak_bytes / (1024.0 * 1024.0)),
                        "peak_traced_bytes": int(peak_bytes),
                        "iterations": int(iters),
                        "objective": obj,
                        "reference_objective": ref_obj,
                        "objective_excess_scaled": exc_scaled,
                        "objective_relative_excess": rel_exc,
                        "stationarity_scaled": stat_scaled,
                        "norm_error": norm_err,
                    }
                )

    elapsed = time.perf_counter() - t_start

    csv_path = output_dir / "experiment_a_measurements.csv"
    fields = [
        "method", "n", "m", "status", "runtime_ms", "runtime_min_ms", "runtime_max_ms",
        "memory_mib", "peak_traced_bytes", "iterations", "objective", "reference_objective",
        "objective_excess_scaled", "objective_relative_excess", "stationarity_scaled", "norm_error",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(all_rows)

    summary = {
        "config": {
            "row_sizes": GRID_SIZES,
            "col_sizes": GRID_SIZES,
            "seed": SEED,
            "repeats": repeats,
            "pgd_iterations": pgd_iterations,
            "pgd_mode": "fixed",
            "dtype": "float64",
            "blas_threads": 1,
            "sampling": "independent entries; alternating +/-180 and +/-240 columns",
        },
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "timer": "perf_counter_ns",
            "memory": "tracemalloc peak in separate solve",
            "elapsed_seconds": elapsed,
        },
        "runtime_fits": fit_models(all_rows, "runtime_ms"),
        "memory_fits": fit_models(all_rows, "memory_mib"),
    }

    summary_path = output_dir / "experiment_a_theory_fit_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved {len(all_rows)} rows to {csv_path} and fits to {summary_path} in {elapsed:.2f}s")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Experiment (a) Rayleigh quotient solver benchmark.")
    default_out = Path(__file__).resolve().parents[2] / "datasets" / "experiment_a"
    parser.add_argument("--output-dir", type=Path, default=default_out, help="Directory for output CSV/JSON.")
    parser.add_argument("--repeats", type=int, default=REPEATS, help="Timing repeats per matrix shape.")
    parser.add_argument("--pgd-iterations", type=int, default=PGD_ITERATIONS, help="Fixed PGD iteration count.")
    args = parser.parse_args()
    run_benchmark(args.output_dir, args.repeats, args.pgd_iterations)


if __name__ == "__main__":
    main()
