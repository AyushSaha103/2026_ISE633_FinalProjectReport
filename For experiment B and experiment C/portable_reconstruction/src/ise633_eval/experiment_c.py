"""Experiment C: identical cached video correspondences for all three solvers."""
from dataclasses import asdict
from collections import Counter
import time
import numpy as np
from .cache import FrameCache
from .common import environment, fingerprint, memory_probe, output_directory, timed, traced, write_csv, write_json
from .geometry import design_matrix
from .pose import EightPointCameraPoseEstimator, EightPointPoseSettings
from .solvers import METHODS, Solver, warmup
from .trajectory import errors


def replay(cache, method, config, pose_settings, phase):
    frame = cache.load(0)
    initial = frame["initial_c2w"]
    R = initial[:3, :3].T
    t = -R @ initial[:3, 3]
    solver = Solver(method, config)
    estimator = EightPointCameraPoseEstimator(R, t, frame["K"], solver=solver, settings=pose_settings)
    previous_depth = frame.get("depth") if cache.metric else None
    per_frame, estimated, truth = [], [], []
    for index in range(1, len(cache)):
        frame = cache.load(index)  # Disk/decompression/copy are outside measurement.
        first, second, K = frame["first"], frame["second"], frame["K"]
        depth = frame.get("depth") if cache.metric else None
        before = solver.pgd_nonconvergence_calls
        def call():
            A = np.ascontiguousarray(design_matrix(first, second))
            return estimator.get_delR_delt(A, previous_depth=previous_depth,
                                          current_depth=depth, K_current=K)
        if phase == "runtime":
            _, value = timed(call)
        elif phase == "memory":
            _, value = traced(call)
        else:
            call()
            value = None
        row = {"frame_index": index, "timestamp_seconds": float(frame["timestamp"]),
               "rows": len(first), "columns": 9, "status": estimator.last_status,
               "success": estimator.last_status.startswith("updated_"),
               "pgd_nonconvergence_calls": solver.pgd_nonconvergence_calls - before,
               "runtime_ms": value if phase == "runtime" else "",
               "peak_traced_bytes": value if phase == "memory" else ""}
        per_frame.append(row)
        estimated.append(estimator.camera_to_world())
        if cache.has_ground_truth:
            truth.append(frame["gt_c2w"])
        previous_depth = depth
    quality = {"ate_rmse_m": None, "translation_rpe_rmse_m": None, "rotation_rpe_rmse_degrees": None}
    if cache.has_ground_truth and cache.metric:
        quality, _, _, _ = errors(estimated, truth)
    return per_frame, quality, np.asarray(estimated), np.asarray(truth)


def run(args, config):
    if args.repeats < 1 or args.warmups < 0:
        raise ValueError("repeats must be positive and warmups nonnegative")
    cache = FrameCache(args.cache, require_depth=not args.monocular)
    out = output_directory(args.output)
    warmup(config)
    settings = EightPointPoseSettings(random_seed=args.seed, ransac_iterations=args.ransac_iterations)
    manifest = {"experiment": "C", "state": "running", "arguments": vars(args),
                "solver_config": asdict(config), "pose_settings": asdict(settings),
                "pgd_backend": config.resolved_backend, "environment": environment(),
                "memory": memory_probe(), "input_manifest_sha256": fingerprint(cache.manifest_path),
                "input_metadata": cache.manifest["metadata"], "metric_depth": cache.metric,
                "ground_truth_available": cache.has_ground_truth,
                "scope": "Design-matrix assembly from cached pixel pairs + robust fundamental fit/RANSAC/refits + pose recovery + depth scale + pose composition.",
                "excluded": "Capture, tracking, resizing, disk/decode, validation/hashing, initialization, CSV, trajectory scoring, plotting and rendering.",
                "geometry_backend": "NumPy batched DLT/essential SVD; adapted from uploaded OpenCV geometry, not byte-identical to historical runner.",
                "trajectory_evaluation": "Frame zero excluded, held poses included; one rigid alignment, no scale fit; consecutive processed post-initialization poses for RPE.",
                "monocular_note": "Meter-valued ATE and translation RPE are omitted in monocular mode; no ground-truth scale is fitted.",
                "pgd_nonconvergence": "Count every max-update sub-solve including rejected RANSAC hypotheses. Such estimates are not replaced; accepted motion and convergence are separate fields."}
    write_json(out / "manifest.json", manifest)
    started = time.perf_counter()
    all_rows, run_rows = [], []
    for method in METHODS:
        for _ in range(args.warmups):
            replay(cache, method, config, settings, "warmup")
    for phase in ("runtime", "memory"):
        for repeat in range(args.repeats):
            order = METHODS[repeat % 3:] + METHODS[:repeat % 3]
            for method in order:
                records, quality, est, gt = replay(cache, method, config, settings, phase)
                for row in records:
                    all_rows.append({"phase": phase, "run": repeat, "solver": method, **row})
                n = len(records)
                values = [r["runtime_ms"] for r in records] if phase == "runtime" else []
                mem = [r["peak_traced_bytes"] for r in records] if phase == "memory" else []
                status_counts = dict(Counter(r["status"] for r in records))
                summary = {"phase": phase, "run": repeat, "solver": method, "frames": n,
                           "mean_runtime_ms": float(np.mean(values)) if values else "",
                           "p95_runtime_ms": float(np.percentile(values, 95)) if values else "",
                           "max_traced_KiB": max(mem) / 1024 if mem else "",
                           "median_traced_KiB": float(np.median(mem)) / 1024 if mem else "",
                           "success_percent": 100 * sum(r["success"] for r in records) / n,
                           "pgd_nonconvergence_frames": sum(r["pgd_nonconvergence_calls"] > 0 for r in records),
                           "pgd_nonconvergence_calls": sum(r["pgd_nonconvergence_calls"] for r in records),
                           **{k: "" if v is None else v for k,v in quality.items()}}
                run_rows.append(summary)
                write_json(out / f"statuses_{phase}_{repeat}_{method}.json", status_counts)
                if phase == "runtime":
                    np.savez_compressed(out / f"trajectory_{repeat}_{method}.npz", estimated_c2w=est, gt_c2w=gt)
                write_csv(out / "runs.csv", run_rows)
                write_csv(out / "per_frame.csv", all_rows)
                print(f"Experiment C: {phase}, run {repeat+1}/{args.repeats}, {method}", flush=True)
    combined = []
    for method in METHODS:
        r = [v for v in run_rows if v["solver"] == method and v["phase"] == "runtime"]
        m = [v for v in run_rows if v["solver"] == method and v["phase"] == "memory"]
        def med(records, key):
            values = [v[key] for v in records if v[key] != ""]
            return float(np.median(values)) if values else ""
        combined.append({"solver": method, "median_run_mean_ms": med(r,"mean_runtime_ms"),
                         "median_run_p95_ms": med(r,"p95_runtime_ms"),
                         "median_run_max_traced_KiB": med(m,"max_traced_KiB"),
                         "median_run_median_traced_KiB": med(m,"median_traced_KiB"),
                         "median_successful_updates_percent": med(r,"success_percent"),
                         "median_pgd_nonconvergence_status_frames": med(r,"pgd_nonconvergence_frames"),
                         **{key: med(r,key) for key in ("ate_rmse_m","translation_rpe_rmse_m","rotation_rpe_rmse_degrees")}})
    write_csv(out / "comparison_summary.csv", combined)
    manifest.update(state="completed", elapsed_seconds=time.perf_counter()-started)
    write_json(out / "manifest.json", manifest)
    from .plotting import plot_c
    plot_c(out)
    return out
