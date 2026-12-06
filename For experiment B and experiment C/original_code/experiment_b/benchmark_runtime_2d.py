"""Compare KKT+eigen, SVD, and preconditioned PGD on every m x 9 size.

Install: py -m pip install numpy numba matplotlib threadpoolctl
Run:     py benchmark_runtime_2d.py

Outputs: runtime_comparison_running_median.png (three lines), runtime_results.csv,
runtime_repeats.csv, and settings.json in a timestamped results folder.
No video, memory tracing or outlier removal is used.
Thick lines: centered running median across 31 neighboring matrix sizes.
Faint lines: original per-size timing measurements. End windows are truncated.
Replot: py benchmark_runtime_2d.py --plot-only PATH_TO_runtime_results.csv

PGD matches the earlier fast preconditioned sphere-descent implementation:
Cholesky preconditioning, analytic great-circle line search, momentum,
objective restart, KKT stopping. This variant does not use Armijo.
All per-solve setup (including A.T@A and the preconditioner) is timed.
Imports, compilation, input generation, validation and plotting are excluded.
"""
import argparse
import csv
import json
import platform
import sys
import time
import webbrowser
from datetime import datetime
from pathlib import Path

try:
    import numpy as np
    import numba
    from numba import njit
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from threadpoolctl import threadpool_limits, threadpool_info
except ImportError as exc:
    raise SystemExit(
        f"Import error: {exc}\nPython: {sys.executable}\n"
        "Install into this interpreter using:\n"
        f'"{sys.executable}" -m pip install numpy numba matplotlib threadpoolctl'
    ) from exc

PGD_TOLERANCE = 1e-10
PGD_MAX_ITERATIONS = 256
PRECONDITIONER_SHIFT = 1e-6

# These helpers are embedded in the delivered notebook.
@njit(cache=True)
def _chol_solve(L, rhs):
    n = len(rhs)
    q = np.empty(n)
    for i in range(n):
        v = rhs[i]
        for j in range(i):
            v -= L[i, j] * q[j]
        q[i] = v / L[i, i]
    for i in range(n - 1, -1, -1):
        v = q[i]
        for j in range(i + 1, n):
            v -= L[j, i] * q[j]
        q[i] = v / L[i, i]
    return q


@njit(cache=True)
def _sphere_step(gram, L, x):
    product = gram @ x
    value = x @ product
    q = _chol_solve(L, value * x - product)
    d = q - x * (x @ q)
    length = np.linalg.norm(d)
    if length <= 1e-30:
        return x.copy()
    d /= length
    gd = gram @ d
    angle = 0.5 * np.arctan2(-2.0 * (x @ gd), (d @ gd) - value)
    candidate = np.cos(angle) * x + np.sin(angle) * d
    return candidate / np.linalg.norm(candidate)


@njit(cache=True)
def _iterate_pgd(gram, L, initial, tolerance, max_iterations):
    f = initial.copy()
    previous = f.copy()
    momentum_state = 1.0
    for k in range(max_iterations + 1):
        product = gram @ f
        value = f @ product
        residual = np.linalg.norm(product - value * f)
        if residual <= tolerance:
            return f, k, True, residual
        if k == max_iterations:
            return f, k, False, residual
        next_state = (1.0 + np.sqrt(1.0 + 4.0 * momentum_state**2)) / 2.0
        beta = (momentum_state - 1.0) / next_state
        y = f + beta * (f - previous)
        y /= np.linalg.norm(y)
        candidate = _sphere_step(gram, L, y)
        delta = candidate - f
        change = 2.0 * ((product - value * f) @ delta)
        change += delta @ (gram @ delta - value * delta)
        if change > 0.0:
            candidate = _sphere_step(gram, L, f)
            next_state = 1.0
        previous = f
        f = candidate
        momentum_state = next_state
    return f, max_iterations, False, residual


def solve_pgd(A, initial):
    # Arbitrary n: the old nine-column and rank>=8 restrictions do not apply.
    gram = A.T @ A
    scale = np.linalg.norm(gram, ord="fro")
    if scale == 0.0:
        return initial.copy(), 0, True, 0.0
    gram /= scale
    shifted = gram.copy()
    diagonal = np.diag_indices(A.shape[1])
    shifted[diagonal] += PRECONDITIONER_SHIFT
    L = np.ascontiguousarray(np.linalg.cholesky(shifted))
    del shifted
    return _iterate_pgd(gram, L, initial, PGD_TOLERANCE, PGD_MAX_ITERATIONS)


def solve_kkt(A, initial):
    # Global minimizer from the smallest eigenvalue of A.T @ A.
    _, vectors = np.linalg.eigh(A.T @ A)
    f = vectors[:, 0].copy()
    f /= np.linalg.norm(f)
    return f, -1, True, np.nan


def solve_svd(A, initial):
    # Reduced SVD avoids allocating a full n x n V for very wide matrices.
    _, _, Vt = np.linalg.svd(A, full_matrices=False)
    m, n = A.shape
    if m >= n:
        f = Vt[-1].copy()
    else:
        # A unit null-space vector. The complement of the thin right-singular
        # basis is in null(A), even if A is rank-deficient. Choose a coordinate
        # with a large complement so projection is numerically well behaved.
        column_energy = np.einsum("ij,ij->j", Vt, Vt)
        j = int(np.argmin(column_energy))
        f = -(Vt.T @ Vt[:, j])
        f[j] += 1.0
    f /= np.linalg.norm(f)
    return f, -1, True, np.nan


SOLVERS = {"KKT+eigen": solve_kkt, "SVD": solve_svd, "PGD": solve_pgd}


def make_inputs(m, n):
    A = np.ascontiguousarray(
        np.random.default_rng([42, int(m), int(n)]).standard_normal((m, n))
    )
    initial = np.random.default_rng([123, int(n)]).standard_normal(n)
    initial /= np.linalg.norm(initial)
    return A, initial



SUMMARY_FIELDS = ["rows", "columns", "solver", "median_runtime_us", "min_runtime_us",
                  "max_runtime_us", "timing_repeats", "calls_per_repeat", "iterations",
                  "converged", "objective", "absolute_objective_discrepancy",
                  "normalized_objective_discrepancy", "constraint_error"]
RAW_FIELDS = ["rows", "columns", "solver", "repeat", "mean_runtime_per_call_us"]


def timed_batch(solver, A, initial, batch_size):
    start = time.perf_counter_ns()
    for _ in range(batch_size):
        result = solver(A, initial)
    runtime_us = (time.perf_counter_ns() - start) / (1000.0 * batch_size)
    return runtime_us, result


def running_median(values, window):
    if type(window) is not int or window < 1 or window % 2 == 0:
        raise ValueError("Median window must be a positive odd integer.")
    half = window // 2
    a = np.asarray(values, dtype=float)
    return np.asarray([np.median(a[max(0,i-half):min(len(a),i+half+1)])
                       for i in range(len(a))])


def create_plot(records, output, median_window=31):
    names = {"KKT+eigen": "KKT + eigen", "SVD": "SVD", "PGD": "Preconditioned PGD"}
    colors = {"KKT+eigen": "#2563EB", "SVD": "#F28C28", "PGD": "#119D8A"}
    fig, ax = plt.subplots(figsize=(13, 7.2))
    for name in SOLVERS:
        values = sorted((r for r in records if r["solver"] == name), key=lambda r:r["rows"])
        x = [r["rows"] for r in values]
        original = [r["median_runtime_us"] for r in values]
        ax.plot(x, original, color=colors[name], linewidth=.8, alpha=.20,
                label="_nolegend_", zorder=1)
        ax.plot(x, running_median(original, median_window),
                label=names[name], color=colors[name], linewidth=2.8, zorder=2)
    first, last = min(r["rows"] for r in records), max(r["rows"] for r in records)
    ticks = sorted({first, last, *[v for v in (200,400,600,800,1000) if first<=v<=last]})
    ax.set_xticks(ticks, [f"{m} × 9" for m in ticks])
    if first < last:
        ax.set_xlim(first, last)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Size of A (rows × columns)", fontsize=20, labelpad=12)
    ax.set_ylabel("Median runtime per solve (µs)", fontsize=20, labelpad=12)
    ax.set_title("Solver runtime versus matrix size", fontsize=24, pad=18)
    ax.tick_params(axis="both", labelsize=15)
    ax.grid(True, alpha=.25)
    ax.legend(fontsize=18, frameon=True)
    not_converged = sum(not r["converged"] for r in records if r["solver"]=="PGD")
    caption = f"Bold: centered {median_window}-size running median (shorter windows at ends). Faint: original per-size measurements."
    if not_converged:
        caption += f"\nPGD iteration-limit cases: {not_converged}; included and flagged in CSV."
    fig.text(.5, .025, caption, ha="center", fontsize=12)
    fig.tight_layout(rect=(0, .08, 1, 1))
    fig.savefig(output, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def run_benchmark(args, folder):
    records = []
    rng_order = np.random.default_rng(2026)
    raw_path = folder / "runtime_repeats.csv"
    with (folder/"runtime_results.csv").open("w",newline="",encoding="utf-8") as summary_file, raw_path.open("w",newline="",encoding="utf-8") as raw_file:
        summary_writer = csv.DictWriter(summary_file,fieldnames=SUMMARY_FIELDS)
        raw_writer = csv.DictWriter(raw_file,fieldnames=RAW_FIELDS)
        summary_writer.writeheader(); raw_writer.writeheader()
        for m in range(args.min_rows,args.max_rows+1):
            # All solvers receive exactly the same A and the same PGD start.
            A, initial = make_inputs(m,9)
            last = {}
            for name, solver in SOLVERS.items():
                last[name] = solver(A,initial)  # Per-shape warm-up: not timed.
            times = {name:[] for name in SOLVERS}
            for repetition in range(args.repeats):
                # Rotate solver order to reduce systematic order effects.
                for name in rng_order.permutation(list(SOLVERS)):
                    duration,last[name] = timed_batch(SOLVERS[name],A,initial,args.batch_size)
                    times[name].append(duration)
                    raw_writer.writerow(dict(rows=m,columns=9,solver=name,repeat=repetition+1,
                                             mean_runtime_per_call_us=duration))
            # SVD is the numerical reference; validation is outside timing.
            reference = float(np.linalg.norm(A@last["SVD"][0])**2)
            scale = float(np.linalg.norm(A,"fro")**2)
            for name in SOLVERS:
                f,iterations,converged,_ = last[name]
                objective = float(np.linalg.norm(A@f)**2)
                gap = abs(objective-reference)
                record = dict(rows=m,columns=9,solver=name,
                    median_runtime_us=float(np.median(times[name])),
                    min_runtime_us=min(times[name]),max_runtime_us=max(times[name]),
                    timing_repeats=args.repeats,calls_per_repeat=args.batch_size,
                    iterations=int(iterations),converged=bool(converged),objective=objective,
                    absolute_objective_discrepancy=gap,
                    normalized_objective_discrepancy=gap/max(scale,np.finfo(float).tiny),
                    constraint_error=float(abs(np.linalg.norm(f)-1)))
                records.append(record)
                summary_writer.writerow(record)
            summary_file.flush();raw_file.flush()
            if m==args.min_rows or m%100==0 or m==args.max_rows:
                print(f"Completed {m} × 9",flush=True)
    return records


def main(argv=None):
    global PGD_TOLERANCE, PGD_MAX_ITERATIONS
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--min-rows",type=int,default=8)
    parser.add_argument("--max-rows",type=int,default=1000)
    parser.add_argument("--repeats",type=int,default=7)
    parser.add_argument("--batch-size",type=int,default=5)
    parser.add_argument("--threads",type=int,default=1)
    parser.add_argument("--max-iterations",type=int,default=256)
    parser.add_argument("--tolerance",type=float,default=1e-10)
    parser.add_argument("--output-root",type=Path,default=Path("solver_runtime_2d_results"))
    parser.add_argument("--open",action="store_true",help="Open the finished PNG in your browser.")
    parser.add_argument("--median-window",type=int,default=31,
                        help="Odd number of neighboring matrix sizes for the centered running median.")
    parser.add_argument("--plot-only",type=Path,
                        help="Path to an existing runtime_results.csv; skips all benchmarking.")
    args=parser.parse_args(argv)
    if args.median_window<1 or args.median_window%2==0:
        parser.error("--median-window must be a positive odd integer.")
    if args.plot_only is not None:
        csv_path=args.plot_only.resolve()
        with csv_path.open(newline="",encoding="utf-8-sig") as stream:
            records=list(csv.DictReader(stream))
        for record in records:
            record["rows"]=int(record["rows"])
            record["median_runtime_us"]=float(record["median_runtime_us"])
            record["converged"]=str(record["converged"]).lower() in ("true","1")
        if not records or any(not any(r["solver"]==name for r in records) for name in SOLVERS):
            parser.error("CSV must contain measurements for all three solvers.")
        output=csv_path.parent/"runtime_comparison_running_median.png"
        create_plot(records,output,args.median_window)
        print(f"Saved PNG: {output}")
        print("Reused existing measurements; no solvers were rerun.")
        if args.open:webbrowser.open(output.as_uri())
        return
    if not 8<=args.min_rows<=args.max_rows:
        parser.error("Require 8 <= min-rows <= max-rows.")
    if any(v<1 for v in (args.repeats,args.batch_size,args.threads,args.max_iterations)):
        parser.error("Repeats, batch size, threads and max iterations must be positive.")
    if not np.isfinite(args.tolerance) or args.tolerance<=0:
        parser.error("Tolerance must be positive and finite.")
    PGD_TOLERANCE=args.tolerance;PGD_MAX_ITERATIONS=args.max_iterations
    folder=args.output_root/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True,exist_ok=False)
    print(f"Python: {sys.executable}\nOutput: {folder.resolve()}",flush=True)
    print(f"Testing every matrix size from {args.min_rows} × 9 to {args.max_rows} × 9.",flush=True)
    print("Compiling/warming PGD before timing...",flush=True)
    with threadpool_limits(limits=args.threads):
        A,initial=make_inputs(12,9)
        for fn in SOLVERS.values():fn(A,initial)
        settings=dict(python=sys.executable,platform=platform.platform(),numpy=np.__version__,
                      numba=numba.__version__,matplotlib=matplotlib.__version__,threadpools=threadpool_info(),
                      configuration={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
                      runtime_scope="median of per-batch mean call durations; includes all solver setup",
                      pgd="preconditioned sphere descent with analytic line search, momentum, restart and KKT stopping; no Armijo")
        (folder/"settings.json").write_text(json.dumps(settings,indent=2),encoding="utf-8")
        records=run_benchmark(args,folder)
    output=folder/"runtime_comparison_running_median.png"
    create_plot(records,output,args.median_window)
    print(f"\nSaved measurements: {(folder/'runtime_results.csv').resolve()}")
    print(f"Saved PNG plot: {output.resolve()}")
    print("Bold lines: running medians. Faint lines: original measurements. No outlier removal.")
    if args.open:webbrowser.open(output.resolve().as_uri())


if __name__=="__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped. Completed rows remain saved in the printed results folder.")
        raise SystemExit(130)
