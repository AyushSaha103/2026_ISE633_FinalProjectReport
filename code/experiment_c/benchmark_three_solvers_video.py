"""Compare KKT, SVD and current PGD on repeated video replays.
Place next to DroneStatePredictor_Offline.py, then run:
    py benchmark_three_solvers_video.py
The script does not edit the solver or offline script. Uses their current
recording/settings. Timing and memory are separate full-replay phases.
Memory means peak additional tracemalloc-tracked allocations per pose call,
not total RAM; native-library allocations can be missed. Warm-ups and initial
frame are excluded. No GUI, encoding, playback waits or online depth timing.
"""
import argparse
from collections import Counter
from dataclasses import replace
from datetime import datetime
import gc
import hashlib
import importlib
import itertools
import json
from pathlib import Path
import platform
import time
import tracemalloc

import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from numba import njit
import DroneStatePredictor_Offline as offline

solver_module = importlib.import_module(
    "Helpers.offline_drone_state_estimator.pose_estimation.EightPointPoseSolver"
)

@njit(cache=False)
def _allocation_probe(n):
    a = np.empty(n, dtype=np.float64)
    for i in range(n):
        a[i] = i
    return a


def probe_traced_arrays():
    # Diagnose coverage; passing this probe does not guarantee all native
    # allocations, particularly library workspaces, are visible.
    a = _allocation_probe(32768)
    expected = a.nbytes
    del a
    tracemalloc.start()
    try:
        a = _allocation_probe(32768)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    del a
    return bool(peak >= expected), int(peak), int(expected)


def run_once(solver_name, recording_folder, seed, *, mode):
    profile_memory = mode == "memory"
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
                if mode == "runtime":
                    start = time.perf_counter_ns()
                A = tracker.get_A_matrix()
                estimator.get_delR_delt(
                    A, K_current=frame.K,
                    previous_depth=previous_depth if offline.ESTIMATOR_USE_DEPTH_SCALE else None,
                    current_depth=depth if offline.ESTIMATOR_USE_DEPTH_SCALE else None,
                )
                elapsed_ms = ((time.perf_counter_ns() - start) / 1e6
                              if mode == "runtime" else None)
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
                "inference_time_ms": elapsed_ms,
                "measurement": mode,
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
    times = np.array([r["inference_time_ms"] for r in scored]) if mode == "runtime" else None
    summary = {
        "measurement": mode,
        "mean_frame_ms": float(times.mean()) if times is not None else None,
        "median_frame_ms": float(np.median(times)) if times is not None else None,
        "p95_frame_ms": float(np.percentile(times, 95)) if times is not None else None,
        "pgd_nonconvergence_status_frames": sum(s == "pgd_did_not_converge" for s in statuses),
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


def save_csv(path, rows):
    pd.DataFrame(rows).to_csv(path, index=False)


def make_plots(directory, frames, coverage):
    frame_data = pd.DataFrame(frames)
    scored = frame_data.loc[~frame_data["initialization_frame"]]
    colors = {"KKT": "teal", "SVD": "steelblue", "PGD": "darkorange"}
    panels = [
        ("runtime", "inference_time_ms", "Inference time (ms)",
         "Pose-estimation runtime", "video_runtime_comparison.png"),
        ("memory", "peak_additional_traced_memory_KiB",
         "Peak additional traced memory (KiB)",
         "Pose-estimation traced memory", "video_memory_comparison.png"),
    ]
    for phase, metric, ylabel, title, filename in panels:
        fig, ax = plt.subplots(figsize=(11, 5))
        for solver in ("KKT", "SVD", "PGD"):
            subset = scored.loc[(scored["measurement"] == phase)
                                & (scored["solver"] == solver)]
            # Median across repeats for each frame; no rolling smoothing.
            curve = subset.groupby("frame_index", sort=True).agg(
                seconds=("video_playback_seconds", "first"),
                value=(metric, "median"),
            )
            ax.plot(curve["seconds"], curve["value"],
                    label=solver, color=colors[solver], linewidth=1.1)
        ax.set_title(title)
        ax.set_xlabel("Video playback time (seconds)")
        ax.set_ylabel(ylabel)
        ax.set_ylim(bottom=0)
        ax.grid(alpha=.25)
        ax.legend()
        note = "Median across repeated runs at each frame; initialization excluded."
        if phase == "memory":
            note += " Traced allocations, not total RAM."
            if not coverage:
                note += " Numba array probe failed; native coverage is incomplete."
        fig.text(.5, .015, note, ha="center", fontsize=8)
        fig.tight_layout(rect=(0, .04, 1, 1))
        fig.savefig(directory / filename, dpi=300)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recording", default=offline.RECORDING_FOLDER)
    parser.add_argument("--repeats", type=int, default=6)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output-dir", default=str(
        Path(__file__).resolve().parent / "Outputs" / "ThreeSolverBenchmark"))
    args = parser.parse_args()
    if args.repeats < 2 or args.warmups < 1 or not 0 <= args.seed < 2**31:
        parser.error("Use repeats >= 2, warmups >= 1 and 0 <= seed < 2**31")
    if tracemalloc.is_tracing():
        raise RuntimeError("Stop existing tracemalloc tracing before running.")
    names = {"KKT": "solve_fundamental_KKT", "SVD": "solve_fundamental_SVD",
             "PGD": "solve_fundamental_pgd"}
    functions = {}
    for name, function_name in names.items():
        function = getattr(solver_module, function_name, None)
        if not callable(function):
            raise RuntimeError(f"Missing {function_name} in EightPointPoseSolver.py")
        functions[name] = function

    directory = Path(args.output_dir) / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    directory.mkdir(parents=True, exist_ok=False)
    coverage, probe_peak, probe_payload = probe_traced_arrays()
    metadata = {
        "recording": str(args.recording), "repeats_per_solver_per_phase": args.repeats,
        "warmups_per_solver_per_phase": args.warmups, "seed": args.seed,
        "solvers": list(names), "python": platform.python_version(),
        "numpy": np.__version__, "opencv": cv2.__version__,
        "platform": platform.platform(),
        "tracker_settings": repr(offline.TRACKER_SETTINGS),
        "estimator_settings": repr(offline.ESTIMATOR_SETTINGS),
        "process_resolution": offline.VIDEO_PROCESS_RESOLUTION,
        "depth_source": offline.ESTIMATOR_DEPTH_SOURCE,
        "use_depth_scale": offline.ESTIMATOR_USE_DEPTH_SCALE,
        "scope": "get_A_matrix + get_delR_delt, including RANSAC and refits",
        "excluded": "initialization; tracking; decoding; depth inference; GUI; encoding; hashing; exports",
        "memory_profiler": "tracemalloc, peak additional live tracked allocations per call",
        "memory_limitations": "Not total RAM. Existing inputs, native workspace and other processes may be untracked.",
        "numba_array_probe_passed": coverage,
        "probe_peak_bytes": probe_peak, "probe_payload_bytes": probe_payload,
        "pgd_settings": {key: repr(getattr(solver_module, key, None)) for key in
                         ("PGD_TOL", "PGD_MAX_ITER", "PGD_RANK_TOL", "PGD_PRECONDITIONER_SHIFT")},
        "runtime_memory_separate": True, "rendering": False, "encoding": False,
    }
    (directory / "settings.json").write_text(json.dumps(metadata, indent=2))
    print(f"Results: {directory}", flush=True)
    print("Solvers: KKT, SVD, PGD. Timing and memory use separate replays.", flush=True)
    print("Memory = additional traced allocations per call, not total RAM.", flush=True)
    if not coverage:
        print("NOTE: compiled array probe was not fully captured; native coverage is incomplete.", flush=True)

    original = solver_module.solve_fundamental
    had_selection = hasattr(solver_module, "FUNDAMENTAL_SOLVER")
    old_selection = getattr(solver_module, "FUNDAMENTAL_SOLVER", None)
    all_summaries, all_frames = [], []
    reference_input = None
    reference_status = {}
    orders = list(itertools.permutations(names))
    try:
        # Compile PGD explicitly before any measured replay.
        warm = getattr(solver_module, "warm_up_pgd", None)
        if callable(warm):
            warm()
        for phase in ("runtime", "memory"):
            print(f"\n=== {phase.upper()} ===", flush=True)
            for warmup in range(args.warmups):
                for solver in names:
                    solver_module.solve_fundamental = functions[solver]
                    solver_module.FUNDAMENTAL_SOLVER = solver
                    print(f"Warm-up {warmup + 1}: {solver} (excluded)", flush=True)
                    summary, _ = run_once(solver, args.recording, args.seed, mode="warmup")
                    if reference_input is None:
                        reference_input = summary["input_sha256"]
                    if summary["input_sha256"] != reference_input:
                        raise RuntimeError("Replay inputs differ. Check tracking/depth determinism.")
                    reference_status.setdefault(solver, summary["status_sha256"])
            for repeat in range(args.repeats):
                order = orders[repeat % len(orders)]
                print(f"Repeat {repeat + 1}: {' -> '.join(order)}", flush=True)
                for position, solver in enumerate(order, 1):
                    solver_module.solve_fundamental = functions[solver]
                    solver_module.FUNDAMENTAL_SOLVER = solver
                    summary, frames = run_once(solver, args.recording, args.seed, mode=phase)
                    if summary["input_sha256"] != reference_input:
                        raise RuntimeError("Replay inputs differ; comparison is not controlled.")
                    if summary["status_sha256"] != reference_status[solver]:
                        print(f"NOTE: {solver} statuses differ from its warm-up.", flush=True)
                    summary.update(repeat=repeat + 1, order_position=position)
                    for row in frames:
                        row.update(repeat=repeat + 1, order_position=position)
                    all_summaries.append(summary)
                    all_frames.extend(frames)
                    save_csv(directory / "runs.csv", all_summaries)
                    save_csv(directory / "per_frame.csv", all_frames)
                    value = (f"mean {summary['mean_frame_ms']:.3f} ms" if phase == "runtime"
                             else f"maximum frame peak {summary['max_frame_peak_KiB']:.3f} KiB")
                    print(f"  {solver}: {value}; successful updates "
                          f"{summary['successful_updates_percent']:.2f}%; "
                          f"PGD nonconvergence status frames {summary['pgd_nonconvergence_status_frames']}", flush=True)
    finally:
        solver_module.solve_fundamental = original
        if had_selection:
            solver_module.FUNDAMENTAL_SOLVER = old_selection
        else:
            del solver_module.FUNDAMENTAL_SOLVER

    runs = pd.DataFrame(all_summaries)
    timing = runs.loc[runs["measurement"] == "runtime"]
    memory = runs.loc[runs["measurement"] == "memory"]
    table = timing.groupby("solver").agg(
        median_run_mean_ms=("mean_frame_ms", "median"),
        median_run_p95_ms=("p95_frame_ms", "median"),
        median_successful_updates_percent=("successful_updates_percent", "median"),
        median_pgd_nonconvergence_status_frames=("pgd_nonconvergence_status_frames", "median"),
    ).join(memory.groupby("solver").agg(
        median_run_max_traced_KiB=("max_frame_peak_KiB", "median"),
        median_run_median_traced_KiB=("median_frame_peak_KiB", "median"),
    )).reindex(names)
    table.to_csv(directory / "comparison_summary.csv")
    make_plots(directory, all_frames, coverage)
    print("\n=== Comparison ===")
    print(table.to_string(float_format=lambda x: f"{x:.3f}"))
    print("PGD failure counts are frame-status counts, not counts of failed RANSAC hypotheses.")
    print("Solvers can produce different RANSAC paths; this compares whole pose calls on matched frame inputs.")
    print(f"Saved CSVs, settings and two plots to: {directory}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted; completed measured runs remain saved.")
