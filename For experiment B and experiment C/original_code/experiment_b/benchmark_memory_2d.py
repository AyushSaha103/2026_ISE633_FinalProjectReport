"""Compare peak additional traced memory of three solvers on every m x 9 size.

Install: py -m pip install numpy numba matplotlib threadpoolctl
Run:     py benchmark_memory_2d.py
Replot:  py benchmark_memory_2d.py --plot-only PATH_TO_memory_results.csv

Bold lines are centered running medians over 31 matrix sizes; faint lines
are original per-size median peaks. Output is a 300-DPI PNG plus CSVs.

Metric: tracemalloc peak allocations during ONE solver call, excluding A,
initial vector, imports, compilation, warm-up, validation and plotting.
A.T@A and preconditioner creation are inside the measurement.
This is NOT total RAM. Native-library / Numba allocations may be missing;
startup probes report observed NumPy and compiled-array coverage.

PGD uses the same preconditioned sphere descent, analytic line search,
momentum, restart and KKT stopping as the runtime script (no Armijo).
No outliers are removed. Never interpret this profiled run as runtime data.
"""
import argparse
import csv
import json
import platform
import sys
import gc
import tracemalloc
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



SUMMARY_FIELDS = ["rows", "columns", "solver", "median_peak_additional_traced_KiB", "min_peak_additional_traced_KiB",
                  "max_peak_additional_traced_KiB", "memory_repeats", "input_A_KiB", "iterations",
                  "converged", "objective", "absolute_objective_discrepancy",
                  "normalized_objective_discrepancy", "constraint_error"]
RAW_FIELDS = ["rows", "columns", "solver", "repeat", "peak_additional_traced_bytes"]


def profile_call(function, *arguments):
    if tracemalloc.is_tracing():
        raise RuntimeError("Stop existing tracemalloc tracing before profiling.")
    gc.collect()  # Outside measurement.
    tracemalloc.start()
    try:
        result = function(*arguments)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return peak, result


@njit(cache=True)
def compiled_array_probe(count):
    return np.arange(count, dtype=np.float64)


def memory_probes():
    compiled_array_probe(16)  # Compile outside measurement.
    count = 262144
    expected = count * 8
    numpy_peak, output = profile_call(np.empty, count)
    del output
    compiled_peak, output = profile_call(compiled_array_probe, count)
    del output
    result = dict(array_payload_bytes=expected, numpy_traced_peak_bytes=numpy_peak,
                  compiled_array_traced_peak_bytes=compiled_peak,
                  numpy_payload_observed=bool(numpy_peak >= .9*expected),
                  compiled_payload_observed=bool(compiled_peak >= .9*expected))
    print(f"Allocation probes: NumPy payload observed={result['numpy_payload_observed']}; "
          f"Numba payload observed={result['compiled_payload_observed']}", flush=True)
    print("Metric: peak additional traced allocations, not total RAM. Native allocations may be missed.",flush=True)
    if not result['numpy_payload_observed']:
        raise RuntimeError("This NumPy build did not expose the test array to tracemalloc; memory curves would be incomplete even for NumPy arrays.")
    return result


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
        original = [r["median_peak_additional_traced_KiB"] for r in values]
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
    ax.set_ylabel("Peak additional traced memory (KiB)", fontsize=20, labelpad=12)
    ax.set_title("Solver traced memory versus matrix size", fontsize=24, pad=18)
    ax.tick_params(axis="both", labelsize=15)
    ax.grid(True, alpha=.25)
    ax.legend(fontsize=18, frameon=True)
    not_converged = sum(not r["converged"] for r in records if r["solver"]=="PGD")
    caption = f"Bold: centered {median_window}-size running median (shorter windows at ends). Faint: original per-size measurements."
    if not_converged:
        caption += f"\nPGD iteration-limit cases: {not_converged}; included and flagged in CSV."
    caption += "\nTraced allocations only; excludes existing A. Native/Numba workspace may be missed."
    fig.text(.5, .018, caption, ha="center", fontsize=12)
    fig.tight_layout(rect=(0, .12, 1, 1))
    fig.savefig(output, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def run_benchmark(args, folder):
    records = []
    rng_order = np.random.default_rng(2026)
    raw_path = folder / "memory_repeats.csv"
    with (folder/"memory_results.csv").open("w",newline="",encoding="utf-8") as summary_file, raw_path.open("w",newline="",encoding="utf-8") as raw_file:
        summary_writer = csv.DictWriter(summary_file,fieldnames=SUMMARY_FIELDS)
        raw_writer = csv.DictWriter(raw_file,fieldnames=RAW_FIELDS)
        summary_writer.writeheader(); raw_writer.writeheader()
        for m in range(args.min_rows,args.max_rows+1):
            # All solvers receive exactly the same A and the same PGD start.
            A, initial = make_inputs(m,9)
            last = {}
            for name, solver in SOLVERS.items():
                last[name] = solver(A,initial)  # Per-shape warm-up: not profiled.
            peaks = {name:[] for name in SOLVERS}
            for repetition in range(args.repeats):
                # Rotate solver order to reduce systematic order effects.
                for name in rng_order.permutation(list(SOLVERS)):
                    peak,last[name] = profile_call(SOLVERS[name],A,initial)
                    peaks[name].append(peak)
                    raw_writer.writerow(dict(rows=m,columns=9,solver=name,repeat=repetition+1,
                                             peak_additional_traced_bytes=peak))
            # SVD is the numerical reference; validation is outside memory profiling.
            reference = float(np.linalg.norm(A@last["SVD"][0])**2)
            scale = float(np.linalg.norm(A,"fro")**2)
            for name in SOLVERS:
                f,iterations,converged,_ = last[name]
                objective = float(np.linalg.norm(A@f)**2)
                gap = abs(objective-reference)
                record = dict(rows=m,columns=9,solver=name,
                    median_peak_additional_traced_KiB=float(np.median(peaks[name]))/1024,
                    min_peak_additional_traced_KiB=min(peaks[name])/1024,
                    max_peak_additional_traced_KiB=max(peaks[name])/1024,
                    memory_repeats=args.repeats,input_A_KiB=A.nbytes/1024,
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
    parser.add_argument("--repeats",type=int,default=3)
    parser.add_argument("--threads",type=int,default=1)
    parser.add_argument("--max-iterations",type=int,default=256)
    parser.add_argument("--tolerance",type=float,default=1e-10)
    parser.add_argument("--output-root",type=Path,default=Path("solver_memory_2d_results"))
    parser.add_argument("--open",action="store_true",help="Open the finished PNG in your browser.")
    parser.add_argument("--median-window",type=int,default=31,
                        help="Odd number of neighboring matrix sizes for the centered running median.")
    parser.add_argument("--plot-only",type=Path,
                        help="Path to an existing memory_results.csv; skips all benchmarking.")
    args=parser.parse_args(argv)
    if args.median_window<1 or args.median_window%2==0:
        parser.error("--median-window must be a positive odd integer.")
    if args.plot_only is not None:
        csv_path=args.plot_only.resolve()
        with csv_path.open(newline="",encoding="utf-8-sig") as stream:
            records=list(csv.DictReader(stream))
        for record in records:
            record["rows"]=int(record["rows"])
            record["median_peak_additional_traced_KiB"]=float(record["median_peak_additional_traced_KiB"])
            record["converged"]=str(record["converged"]).lower() in ("true","1")
        if not records or any(not any(r["solver"]==name for r in records) for name in SOLVERS):
            parser.error("CSV must contain measurements for all three solvers.")
        output=csv_path.parent/"memory_comparison_running_median.png"
        create_plot(records,output,args.median_window)
        print(f"Saved PNG: {output}")
        print("Reused existing measurements; no solvers were rerun.")
        if args.open:webbrowser.open(output.as_uri())
        return
    if not 8<=args.min_rows<=args.max_rows:
        parser.error("Require 8 <= min-rows <= max-rows.")
    if any(v<1 for v in (args.repeats,args.threads,args.max_iterations)):
        parser.error("Repeats, threads and max iterations must be positive.")
    if not np.isfinite(args.tolerance) or args.tolerance<=0:
        parser.error("Tolerance must be positive and finite.")
    PGD_TOLERANCE=args.tolerance;PGD_MAX_ITERATIONS=args.max_iterations
    folder=args.output_root/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True,exist_ok=False)
    print(f"Python: {sys.executable}\nOutput: {folder.resolve()}",flush=True)
    print(f"Testing every matrix size from {args.min_rows} × 9 to {args.max_rows} × 9.",flush=True)
    print("Compiling/warming PGD before memory profiling...",flush=True)
    with threadpool_limits(limits=args.threads):
        A,initial=make_inputs(12,9)
        for fn in SOLVERS.values():fn(A,initial)
        probes=memory_probes()
        settings=dict(allocation_probes=probes,python=sys.executable,platform=platform.platform(),numpy=np.__version__,
                      numba=numba.__version__,matplotlib=matplotlib.__version__,threadpools=threadpool_info(),
                      configuration={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
                      memory_scope="median per-call tracemalloc peak in KiB; excludes existing input A and initial f; includes solver setup; native/Numba allocations may be missed",
                      pgd="preconditioned sphere descent with analytic line search, momentum, restart and KKT stopping; no Armijo")
        (folder/"settings.json").write_text(json.dumps(settings,indent=2),encoding="utf-8")
        records=run_benchmark(args,folder)
    output=folder/"memory_comparison_running_median.png"
    create_plot(records,output,args.median_window)
    print(f"\nSaved measurements: {(folder/'memory_results.csv').resolve()}")
    print(f"Saved PNG plot: {output.resolve()}")
    print("Bold lines: running medians. Faint lines: original measurements. No outlier removal.")
    if args.open:webbrowser.open(output.resolve().as_uri())


if __name__=="__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped. Completed rows remain saved in the printed results folder.")
        raise SystemExit(130)
