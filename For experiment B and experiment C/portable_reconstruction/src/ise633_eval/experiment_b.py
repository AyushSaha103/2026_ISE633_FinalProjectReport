"""Experiment B: one deterministic random matrix per row count, nine columns."""
from dataclasses import asdict
import time
import numpy as np
from .common import environment, memory_probe, output_directory, timed, traced, write_csv, write_json
from .solvers import METHODS, Solver, diagnostics, warmup

def run(args, config):
    if args.min_rows < 8 or args.max_rows < args.min_rows or args.step < 1 or args.repeats < 1:
        raise ValueError("Require 8 <= min_rows <= max_rows, positive step and repeats")
    out = output_directory(args.output)
    warmup(config)
    probe = memory_probe()
    manifest = {"experiment": "B", "state": "running", "arguments": vars(args),
                "solver_config": asdict(config), "pgd_backend": config.resolved_backend,
                "environment": environment(), "memory": probe,
                "timing_scope": "Numerical solver plus validation/rank guards; excludes generation, initialization, diagnostics, CSV and plotting.",
                "distribution": "Independent standard-normal entries; RNG SeedSequence([seed, row_count]).",
                "quality_reference": "Squared norm A @ f_svd; absolute and signed gaps retained; 8x9 optimum also known to be zero.",
                "note": "Rank guards differ by solver. PGD rank guard copies A; this extra memory is included."}
    write_json(out / "manifest.json", manifest)
    rows, samples = [], []
    started = time.perf_counter()
    for n in range(args.min_rows, args.max_rows + 1, args.step):
        A = np.ascontiguousarray(np.random.default_rng([args.seed, n]).standard_normal((n, 9)))
        reference = Solver("SVD", config)(A)
        if not reference.usable:
            raise RuntimeError(f"Reference rank check failed for n={n}")
        optimum = float(np.dot(A @ reference.f, A @ reference.f))
        frobenius_sq = float(np.sum(A * A))
        # Rotate order to reduce consistent first/last-method bias.
        order = METHODS[(n - args.min_rows) % 3:] + METHODS[:(n - args.min_rows) % 3]
        for method in order:
            solver = Solver(method, config)
            solver(A)  # Per-shape warmup, not measured.
            durations = []
            for repeat in range(args.repeats):
                result, ms = timed(lambda: solver(A))
                durations.append(ms)
                samples.append({"rows": n, "columns": 9, "solver": method,
                                "repeat": repeat, "runtime_ms": ms})
            measured, peak = traced(lambda: solver(A))
            diag = diagnostics(A, measured)  # Outside both measurement regions.
            gap = diag["objective"] - optimum
            rows.append({"rows": n, "columns": 9, "solver": method,
                         "runtime_median_ms": float(np.median(durations)),
                         "runtime_min_ms": min(durations), "runtime_max_ms": max(durations),
                         "peak_traced_bytes": peak, **diag, "reference_objective": optimum,
                         "objective_gap_signed": gap, "objective_gap_absolute": abs(gap),
                         "objective_gap_scaled": abs(gap) / frobenius_sq,
                         "frobenius_sq": frobenius_sq})
        if len(rows) % 150 == 0:
            write_csv(out / "per_size.csv", rows)
            print(f"Experiment B: completed through {n} x 9", flush=True)
    write_csv(out / "per_size.csv", rows)
    write_csv(out / "timing_samples.csv", samples)
    summary = []
    for method in METHODS:
        group = [r for r in rows if r["solver"] == method]
        summary.append({"solver": method, "sizes": len(group),
                        "usable_sizes": sum(r["status"] in ("ok", "converged", "max_updates") for r in group),
                        "converged_sizes": sum(r["status"] == "converged" for r in group) if method == "PGD" else "",
                        "median_updates": float(np.median([r["updates"] for r in group])) if method == "PGD" else "",
                        "max_absolute_objective_gap": max(r["objective_gap_absolute"] for r in group),
                        "max_scaled_objective_gap": max(r["objective_gap_scaled"] for r in group)})
    write_csv(out / "summary.csv", summary)
    manifest.update(state="completed", elapsed_seconds=time.perf_counter() - started)
    write_json(out / "manifest.json", manifest)
    from .plotting import plot_b
    plot_b(out)
    return out
