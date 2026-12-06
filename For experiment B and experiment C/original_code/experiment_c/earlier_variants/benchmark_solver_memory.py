"""Repeated headless memory benchmark for the existing trajectory estimator.

Put beside DroneStatePredictor_Offline.py and run:
    py benchmark_solver_memory.py
Optional:
    py benchmark_solver_memory.py --repeats 6 --solvers KKT SVD PGD

Every measured frame starts/stops tracemalloc around get_A_matrix plus
get_delR_delt. Reports peak additional traced allocations for this call, not
whole-process RAM, not cumulative memory, and not necessarily all native-library
workspace. Existing frame/depth storage, tracking, decoding, visualization,
video encoding, hashing, and CSV export are outside the traced region.
Warm-up replays run without tracing and are excluded. Initialization is marked
in the per-frame CSV and excluded from per-run summaries. No runtime timings
are reported because tracing adds overhead. Does not edit project files.
"""
import argparse
from collections import Counter
import csv
from datetime import datetime
import gc
import hashlib
import importlib
import json
from pathlib import Path
import platform
import tracemalloc

import cv2
import numpy as np
import DroneStatePredictor_Offline as offline

solver_module = importlib.import_module(
    "Helpers.offline_drone_state_estimator.pose_estimation.EightPointPoseSolver"
)


def run_once(solver_name, recording_folder, seed, *, profile_memory=True):
    """Fresh tracker, estimator, and RNG state for every full-recording replay."""
    if tracemalloc.is_tracing():
        raise RuntimeError("Stop existing tracemalloc tracing before running this memory benchmark")
    cv2.setRNGSeed(seed)
    np.random.seed(seed)
    gc.collect()
    tracker = offline.OpticalFlowTracker(offline.TRACKER_SETTINGS)
    # Preserve all estimator settings while explicitly fixing its random seed.
    from dataclasses import replace
    settings = replace(offline.ESTIMATOR_SETTINGS, random_seed=seed)
    depth_provider = (
        offline.FrameDepthProvider(
            offline.ESTIMATOR_DEPTH_SOURCE,
            model_path=offline.YOLO_DEPTH_MODEL,
            image_size=offline.YOLO_DEPTH_INFERENCE_SIZE,
            device=offline.YOLO_DEPTH_DEVICE,
        ) if offline.ESTIMATOR_USE_DEPTH_SCALE else None
    )
    estimator, previous_depth = None, None
    rows = []
    input_digest = hashlib.sha256()
    offline.validate_process_resolution(offline.VIDEO_PROCESS_RESOLUTION)

    with offline.RgbdRecordingReader(recording_folder) as recording:
        expected_frames = recording.frame_count
        fps = float(recording.video_fps)
        for step, frame in enumerate(recording):
            frame = offline.resize_recorded_frame(frame, offline.VIDEO_PROCESS_RESOLUTION)
            if estimator is None:
                estimator = offline.EightPointCameraPoseEstimator(
                    frame.R, frame.t, frame.K, settings=settings
                )
            tracker.update(frame.bgr, frame.time_seconds, frame_index=frame.frame_index)
            depth = depth_provider.get_depth(frame) if depth_provider is not None else None

            peak_KiB = None
            if profile_memory:
                tracemalloc.start()
            try:
                A = tracker.get_A_matrix()
                estimator.get_delR_delt(
                    A, K_current=frame.K,
                    previous_depth=previous_depth if offline.ESTIMATOR_USE_DEPTH_SCALE else None,
                    current_depth=depth if offline.ESTIMATOR_USE_DEPTH_SCALE else None,
                )
                if profile_memory:
                    _, peak_bytes = tracemalloc.get_traced_memory()
                    peak_KiB = peak_bytes / 1024
            finally:
                if profile_memory:
                    tracemalloc.stop()
            previous_depth = depth

            # Outside memory profiling: verify identical replay inputs.
            input_digest.update(np.asarray(A.shape, dtype=np.int64).tobytes())
            for value in (A, frame.K):
                input_digest.update(np.ascontiguousarray(value, dtype=np.float64).tobytes())
            input_digest.update(np.asarray([frame.frame_index, frame.time_seconds], dtype=np.float64).tobytes())
            if depth is not None:
                input_digest.update(np.asarray(depth.shape, dtype=np.int64).tobytes())
                input_digest.update(np.ascontiguousarray(depth, dtype=np.float64).tobytes())
            rows.append({
                "solver": solver_name,
                "frame_index": int(frame.frame_index),
                "video_playback_seconds": step / fps,
                "initialization_frame": step == 0,
                "peak_additional_traced_memory_KiB": peak_KiB,
                "memory_profiled": profile_memory,
                "A_rows": int(A.shape[0]),
                "status": str(estimator.last_status),
            })

    if len(rows) != expected_frames:
        raise RuntimeError(f"Incomplete replay: read {len(rows)} of {expected_frames} frames")
    scored = rows[1:]  # Exclude the pose initialized from ground truth.
    if not scored:
        raise ValueError("The recording must contain at least two frames")
    peaks = np.array([r["peak_additional_traced_memory_KiB"] for r in scored]) if profile_memory else None
    statuses = [r["status"] for r in scored]
    summary = {
        "solver": solver_name,
        "evaluated_frames": len(scored),
        "mean_frame_peak_KiB": float(peaks.mean()) if profile_memory else None,
        "median_frame_peak_KiB": float(np.median(peaks)) if profile_memory else None,
        "p95_frame_peak_KiB": float(np.percentile(peaks, 95)) if profile_memory else None,
        "max_frame_peak_KiB": float(peaks.max()) if profile_memory else None,
        "successful_updates_percent": float(100 * np.mean([
            s in ("updated_metric", "updated_monocular_scale") for s in statuses
        ])),
        "input_sha256": input_digest.hexdigest(),
        "status_sha256": hashlib.sha256("\n".join(statuses).encode()).hexdigest(),
        "status_counts": json.dumps(dict(Counter(statuses)), sort_keys=True),
    }
    return summary, rows


def _write_csv(path, rows):
    with Path(path).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=6,
                        help="Measured full-recording replays per solver (default: 6)")
    parser.add_argument("--warmups", type=int, default=1,
                        help="Unreported full-recording warm-ups per solver (minimum: 1)")
    parser.add_argument("--solvers", nargs="+", choices=["KKT", "SVD", "PGD"], default=["KKT", "SVD"])
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--recording", default=offline.RECORDING_FOLDER)
    parser.add_argument("--output-dir", default=str(
        Path(__file__).resolve().parent / "Outputs" / "SolverMemoryBenchmark"
    ))
    args = parser.parse_args()
    if args.repeats < 2 or args.warmups < 1 or not 0 <= args.seed < 2**31:
        parser.error("Use repeats >= 2, warmups >= 1, and 0 <= seed < 2**31")
    if len(set(args.solvers)) != len(args.solvers):
        parser.error("Each solver must appear only once")
    if tracemalloc.is_tracing():
        raise RuntimeError("Stop existing tracemalloc before running the memory benchmark")

    names = {"KKT": "solve_fundamental_KKT", "SVD": "solve_fundamental_SVD", "PGD": "solve_fundamental_pgd"}
    functions = {}
    for name in args.solvers:
        function = getattr(solver_module, names[name], None)
        if not callable(function):
            raise ValueError(f"{names[name]} must be defined in EightPointPoseSolver.py")
        functions[name] = function

    directory = Path(args.output_dir) / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    directory.mkdir(parents=True, exist_ok=False)
    metadata = {
        "recording": str(args.recording), "solvers": args.solvers,
        "repeats_per_solver": args.repeats, "warmups_per_solver": args.warmups,
        "random_seed": args.seed, "python": platform.python_version(),
        "numpy": np.__version__, "opencv": cv2.__version__, "platform": platform.platform(),
        "tracker_settings": repr(offline.TRACKER_SETTINGS),
        "estimator_settings": repr(offline.ESTIMATOR_SETTINGS),
        "process_resolution": offline.VIDEO_PROCESS_RESOLUTION,
        "use_depth_scale": offline.ESTIMATOR_USE_DEPTH_SCALE,
        "depth_source": offline.ESTIMATOR_DEPTH_SOURCE,
        "measurement": "Peak additional traced allocations per pose-estimation call, in KiB",
        "memory_scope": "get_A_matrix + get_delR_delt only; initialization excluded from summaries",
        "limitations": "Excludes existing inputs and other processes; native-library workspace may be untracked. Not total process RAM.",
        "rendering": False, "encoding": False, "memory_tracing": True,
        "warmups_traced": False, "runtime_measurements": False,
    }
    (directory / "settings.json").write_text(json.dumps(metadata, indent=2))
    print("Headless repeated memory benchmark: no display, recording, or playback waits.", flush=True)
    print(f"{args.warmups} warm-up(s) + {args.repeats} measured replays per solver.", flush=True)
    print(f"Results: {directory}", flush=True)

    original = solver_module.solve_fundamental
    selected_before = getattr(solver_module, "FUNDAMENTAL_SOLVER", None)
    had_selection = hasattr(solver_module, "FUNDAMENTAL_SOLVER")
    summaries, frame_rows = [], []
    reference_inputs = None
    reference_statuses = {}
    try:
        for warmup in range(args.warmups):
            for name in args.solvers:
                solver_module.solve_fundamental = functions[name]
                solver_module.FUNDAMENTAL_SOLVER = name
                print(f"Warm-up {warmup + 1}: {name} (excluded)", flush=True)
                summary, _ = run_once(name, args.recording, args.seed, profile_memory=False)
                if reference_inputs is None:
                    reference_inputs = summary["input_sha256"]
                if summary["input_sha256"] != reference_inputs:
                    raise RuntimeError("Replay inputs differ; stop and check tracking/depth determinism")
                reference_statuses.setdefault(name, summary["status_sha256"])

        for repeat in range(args.repeats):
            # For KKT/SVD this alternates AB, BA. Rotation also supports 3 solvers.
            offset = repeat % len(args.solvers)
            order = args.solvers[offset:] + args.solvers[:offset]
            print(f"\nMeasured repeat {repeat + 1}: {' -> '.join(order)}", flush=True)
            for position, name in enumerate(order, start=1):
                solver_module.solve_fundamental = functions[name]
                solver_module.FUNDAMENTAL_SOLVER = name
                print(f"  Running {name} ...", flush=True)
                summary, frames = run_once(name, args.recording, args.seed)
                if summary["input_sha256"] != reference_inputs:
                    raise RuntimeError("Replay inputs differ; memory comparison would not be controlled")
                if summary["status_sha256"] != reference_statuses[name]:
                    print(f"  NOTE: {name} produced different frame statuses from its warm-up.", flush=True)
                summary.update(repeat=repeat + 1, order_position=position)
                summaries.append(summary)
                for row in frames:
                    row.update(repeat=repeat + 1, order_position=position)
                frame_rows.extend(frames)
                # Save completed runs progressively, so Ctrl+C preserves prior results.
                _write_csv(directory / "memory_runs.csv", summaries)
                _write_csv(directory / "memory_per_frame.csv", frame_rows)
                print(f"  {name}: maximum frame peak {summary['max_frame_peak_KiB']:.3f} KiB; "
                      f"median frame peak {summary['median_frame_peak_KiB']:.3f} KiB", flush=True)
    finally:
        solver_module.solve_fundamental = original
        if had_selection:
            solver_module.FUNDAMENTAL_SOLVER = selected_before
        elif hasattr(solver_module, "FUNDAMENTAL_SOLVER"):
            del solver_module.FUNDAMENTAL_SOLVER

    print("\nRepeated memory summary (additional traced allocations, not total RAM):")
    print(f"{'Solver':<8}{'Runs':>6}{'Median run max (KiB)':>24}{'Run-max range (KiB)':>26}{'Median run median (KiB)':>27}")
    for name in args.solvers:
        subset = [r for r in summaries if r["solver"] == name]
        maxima = [r["max_frame_peak_KiB"] for r in subset]
        medians = [r["median_frame_peak_KiB"] for r in subset]
        bounds = f"{min(maxima):.3f} - {max(maxima):.3f}"
        print(f"{name:<8}{len(subset):>6}{np.median(maxima):>24.3f}"
              f"{bounds:>26}{np.median(medians):>27.3f}")
    print("Run max = largest per-call traced peak among post-initialization frames.")
    print("Per-frame CSV supports a median-across-runs curve at each video timestamp.")
    print("Do not use this profiling experiment for runtime comparisons.")
    print(f"Saved memory_per_frame.csv, memory_runs.csv and settings.json to: {directory}")



if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nBenchmark interrupted. Completed measured runs remain saved.")
