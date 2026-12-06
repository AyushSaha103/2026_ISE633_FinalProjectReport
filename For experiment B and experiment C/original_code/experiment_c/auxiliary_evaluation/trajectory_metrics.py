"""Offline evaluation of synchronized camera trajectories; requires only NumPy.

Each input has shape (N, 4, 4). Row i must refer to the SAME frame/time in both
arrays. Supply absolute camera-to-world poses, not pairwise motion matrices.
If you have world-to-camera poses, invert each valid pose before evaluation.
Ground truth and estimates must describe the same camera (apply body/camera
extrinsics first if necessary). Ground-truth positions must be in metres.
Represent failed estimates by NaN matrices or set tracked[i]=False explicitly.
A repeated fallback pose is a failure and must not be marked as tracked.

This module performs offline evaluation; it does not modify the estimator.
"""
import csv
import json
from pathlib import Path
import numpy as np


def _check_poses(poses, name):
    if poses.ndim != 3 or poses.shape[1:] != (4, 4):
        raise ValueError(f"{name} must have shape (N, 4, 4)")
    finite = np.isfinite(poses).all(axis=(1, 2))
    if finite.any():
        good = poses[finite]
        if not np.allclose(good[:, 3, :], [0, 0, 0, 1], atol=1e-6):
            raise ValueError(f"{name}: invalid homogeneous bottom row")
        rotations = good[:, :3, :3]
        if not (np.allclose(rotations.transpose(0, 2, 1) @ rotations,
                            np.eye(3), atol=1e-5)
                and np.allclose(np.linalg.det(rotations), 1, atol=1e-5)):
            raise ValueError(f"{name}: rotations must belong to SO(3)")
    return finite


def evaluate_trajectory(gt_poses, estimated_poses, *, tracked=None,
                        frame_runtime_seconds=None, rpe_interval_frames=1,
                        alignment="se3", output_dir=None):
    """Compute ATE RMSE, translation/rotation RPE RMSE, tracking and timing.

    alignment: 'se3' for known metric scale; 'sim3' for unknown global scale;
               'none' if both trajectories already share a coordinate frame.
    rpe_interval_frames: positive integer on the ORIGINAL matched frame grid.
        Example: use 30 for a one-second interval ONLY if the arrays contain
        every frame at a constant 30 Hz. Missing frames are not compressed.
    tracked: optional length-N boolean mask indicating successful pose outputs.
        Default is all finite estimated poses. Mark fallback poses False.
    frame_runtime_seconds: optional length-N array; include failed attempts too.
    output_dir: optionally save metrics.json and per_frame_errors.csv.

    ATE uses one global trajectory alignment, never a separate fit per frame.
    RPE uses the same scale correction and pairs whose two endpoints are valid.
    Low error on a small successfully tracked subset can be misleading: inspect
    tracking success and evaluated-frame coverage alongside errors.
    """
    gt = np.asarray(gt_poses, dtype=float)
    est = np.asarray(estimated_poses, dtype=float)
    finite_gt = _check_poses(gt, "gt_poses")
    finite_est = _check_poses(est, "estimated_poses")
    if gt.shape != est.shape or len(gt) == 0:
        raise ValueError("Trajectories must have the same nonempty shape")
    if alignment not in ("none", "se3", "sim3"):
        raise ValueError("alignment must be 'none', 'se3', or 'sim3'")
    if (not isinstance(rpe_interval_frames, (int, np.integer))
            or isinstance(rpe_interval_frames, bool) or rpe_interval_frames < 1):
        raise ValueError("rpe_interval_frames must be a positive integer")

    n = len(gt)
    if tracked is None:
        tracked = finite_est.copy()
    else:
        tracked = np.asarray(tracked, dtype=bool)
        if tracked.shape != (n,):
            raise ValueError("tracked must have length N")
    successful = tracked & finite_est
    valid = successful & finite_gt
    ids = np.flatnonzero(valid)
    if len(ids) < 3:
        raise ValueError("Need at least three successful matched poses")

    x, y = est[valid, :3, 3], gt[valid, :3, 3]
    rotation, translation, scale = np.eye(3), np.zeros(3), 1.0
    alignment_rank = None
    if alignment != "none":
        xc, yc = x - x.mean(axis=0), y - y.mean(axis=0)
        covariance = yc.T @ xc / len(x)
        alignment_rank = int(np.linalg.matrix_rank(covariance))
        if alignment_rank == 0:
            raise ValueError("Trajectory has no correlated motion for alignment; "
                             "use alignment='none' if coordinates already match")
        U, singular, Vt = np.linalg.svd(covariance)
        signs = np.ones(3)
        signs[-1] = np.linalg.det(U @ Vt)
        rotation = U @ np.diag(signs) @ Vt
        if alignment == "sim3":
            variance = np.sum(xc * xc) / len(x)
            scale = float(singular @ signs / variance)
            if not np.isfinite(scale) or scale <= 0:
                raise ValueError("Could not obtain a valid global scale")
        translation = y.mean(axis=0) - scale * rotation @ x.mean(axis=0)

    aligned = est.copy()
    aligned[successful, :3, :3] = rotation @ est[successful, :3, :3]
    aligned[successful, :3, 3] = (
        scale * (est[successful, :3, 3] @ rotation.T) + translation
    )
    errors = np.full(n, np.nan)
    errors[valid] = np.linalg.norm(aligned[valid, :3, 3] - gt[valid, :3, 3], axis=1)

    delta = rpe_interval_frames
    first = np.arange(max(0, n - delta))
    first = first[valid[first] & valid[first + delta]]
    second = first + delta
    trans_errors, rot_errors = [], []
    for i, j in zip(first, second):
        Rg, Re = gt[i, :3, :3], aligned[i, :3, :3]
        gt_rotation = Rg.T @ gt[j, :3, :3]
        est_rotation = Re.T @ aligned[j, :3, :3]
        gt_translation = Rg.T @ (gt[j, :3, 3] - gt[i, :3, 3])
        est_translation = Re.T @ (aligned[j, :3, 3] - aligned[i, :3, 3])
        trans_errors.append(np.linalg.norm(est_translation - gt_translation))
        rotation_error = gt_rotation.T @ est_rotation
        angle = np.arccos(np.clip((np.trace(rotation_error) - 1) / 2, -1, 1))
        rot_errors.append(np.degrees(angle))

    def rmse(values):
        return float(np.sqrt(np.mean(np.square(values)))) if len(values) else None

    metrics = {
        "alignment": alignment,
        "alignment_scale": float(scale),
        "alignment_covariance_rank": alignment_rank,
        "attempted_frames": n,
        "successful_frames": int(successful.sum()),
        "tracking_success_percent": float(100 * successful.sum() / n),
        "evaluated_frames": len(ids),
        "evaluated_frame_coverage_percent": float(100 * len(ids) / n),
        "ate_rmse_m": rmse(errors[valid]),
        "rpe_interval_frames": int(delta),
        "rpe_pairs": len(first),
        "rpe_translation_rmse_m": rmse(trans_errors),
        "rpe_rotation_rmse_deg": rmse(rot_errors),
    }
    if frame_runtime_seconds is not None:
        times = np.asarray(frame_runtime_seconds, dtype=float)
        if times.shape != (n,):
            raise ValueError("frame_runtime_seconds must have length N")
        finite_times = times[np.isfinite(times)]
        if (finite_times < 0).any():
            raise ValueError("Runtime must be nonnegative")
        metrics["timed_frames"] = len(finite_times)
        for name, value in (("mean", np.mean(finite_times) if len(finite_times) else None),
                            ("median", np.median(finite_times) if len(finite_times) else None),
                            ("p95", np.percentile(finite_times, 95) if len(finite_times) else None)):
            metrics[f"runtime_{name}_ms"] = float(1000 * value) if value is not None else None

    if output_dir is not None:
        directory = Path(output_dir)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False))
        with (directory / "per_frame_errors.csv").open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["frame_index", "tracked", "used_for_accuracy", "position_error_m"])
            for i in range(n):
                writer.writerow([i, bool(successful[i]), bool(valid[i]),
                                 float(errors[i]) if valid[i] else ""])
    return metrics
